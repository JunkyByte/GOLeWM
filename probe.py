"""Probe a world-model encoder for privileged physical state.

Encodes a sample of dataset frames with a checkpoint's encoder and predicts
each privileged-state dimension from the latent. Two probes share the split:
an affine ridge regression, and a fixed MLP with one hidden layer of width
64 and a GELU. That MLP is a declared choice for this probe, not a setting
taken from a paper. It is trained with AdamW (lr 1e-3, weight decay 1e-2,
batch 64) for at most 200 epochs. A slice of the training split is held out,
and the weights with the best validation loss are restored. Latents and
targets are standardized on the fit split. Reported scores are
the coefficient of determination R^2 and the Pearson correlation r. They are
different metrics: neither squaring r nor taking the square root of R^2 makes
them interchangeable.

Dataset, img_size, and model architecture are read from the checkpoint dir
(`config.yaml` + `config.json`). Privileged columns are inferred from the
dataset family (PushT `state`, OGBench cube ee/block pos, TwoRoom agent, Reacher joints and target).

GOLeWM (and any encoder that returns both an aggregated `emb` and per-slot
features) is probed twice: once on `emb`, and once on the real slots pooled
with `--slot-agg` (concat by default), same as slot JEPA. That separates
underlying slot quality from what the aggregator keeps.

Each slot index is also probed on its own, so a high score on one index shows
what that slot carries. When an aggregated embedding or slots are
present, two entropy ranks and a PCA variance curve (components at every
1% of explained variance) are logged on the embedding, on the concatenated
slots, and on each slot. ``effective_rank`` is the entropy of the unsquared
singular values of the uncentered features. ``cov_effective_rank`` is the
entropy of the centered covariance eigenvalues (squared singular values of
``X - mean(X)``, with no per-coordinate standardization or whitening).
``total_variance`` is the trace of that sample second moment, so a low rank
can be read next to how much the features move. When the encoder returns slot
masks, each real slot's
mask centroid `(cx, cy)` is scored against the rendered state position in that
same frame: direct match, a Hungarian assignment (fixed index, framewise
match), and a 100-permutation shuffle of the test positions. The localization
score averages per-axis R^2. Centroids, object positions, and the split are
saved beside the summary so the control can be recomputed without the encoder.

A second sample of consecutive frames (at the training frameskip) probes the
action that links them: `[z_t, z_{t+1}]` from `emb`, from mean-pooled slots,
from concatenated slots, and from each slot alone. The action scores are new
probes, separate from the trained inverse head.

    python probe.py --policy golewm/weights_epoch_20.pt
    bash submit.sh probe GOLeWM-pusht-4slots-s3072
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("MUJOCO_GL", "glfw" if sys.platform == "darwin" else "egl")

import argparse
import json
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from torchvision.transforms import v2 as transforms


import stable_worldmodel as swm

from golewm.model import effective_rank, slot_spatial_descriptor
from golewm.state_pixels import kind_of, project_state
from golewm.loading import instantiate_frozen, load_model_cfg, load_train_yaml, resolve_weights
from golewm.utils import infer_img_size, to_hwc

# (dataset-name substring, [(hdf5_key, dim_labels or None), ...])

_DATASET_TARGETS = (
    (
        "pusht",
        [
            (
                "state",
                [
                    "agent_x",
                    "agent_y",
                    "block_x",
                    "block_y",
                    "block_angle",
                ],
            )
        ],
    ),
    (
        "cube",
        [
            ("proprio_effector_pos", ["ee_x", "ee_y", "ee_z"]),
            ("privileged_block_0_pos", ["block_x", "block_y", "block_z"]),
        ],
    ),
    ("ogbench", [("proprio_effector_pos", ["ee_x", "ee_y", "ee_z"])]),
    ("tworoom", [("proprio", ["agent_x", "agent_y"])]),
    (
        "reacher",
        [
            (
                "observation",
                [
                    "shoulder",
                    "wrist",
                    "to_target_x",
                    "to_target_y",
                ],
            )
        ],
    ),
)


def infer_targets(dataset_name: str, state_key: str | None):
    if state_key:
        return [(state_key, None)]
    n = dataset_name.lower()
    for needle, spec in _DATASET_TARGETS:
        if needle in n:
            return spec
    return [("state", None)]


def apply_target_columns(y, labels, key):
    """Restrict (N, D) `y` to the named probe columns."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2:
        y = y.reshape(y.shape[0], -1)
    if labels is not None and y.shape[1] > len(labels):
        y = y[:, : len(labels)]
    if labels is None or len(labels) != y.shape[1]:
        labels = [f"{key}[{d}]" for d in range(y.shape[1])]
    return y, list(labels)


def squeeze_time(x: np.ndarray) -> np.ndarray:
    if x.ndim >= 3 and x.shape[1] == 1:
        return x[:, 0]
    return x


def extract_latents(model, pixels: torch.Tensor, actions: torch.Tensor | None = None):
    """pixels (B, T, C, H, W) -> emb, slots, slot masks. Missing tensors are None."""
    info = {"pixels": pixels}
    if actions is not None:
        info["action"] = actions
    out = model.encode(info)
    slots = out.get("slots")
    masks = out.get("slot_masks")
    emb = out.get("emb")
    if emb is None and slots is None:
        raise RuntimeError(f"{type(model).__name__}.encode() returned neither 'emb' nor 'slots'")
    return emb, slots, masks


def pool_slots(slots: np.ndarray, slot_agg: str) -> np.ndarray:
    """(N, K, D) -> (N, D) for mean, (N, K*D) for concat."""
    if slot_agg == "mean":
        return slots.mean(1)
    return slots.reshape(slots.shape[0], -1)


def split_indices(n: int, rng: np.random.Generator):
    perm = rng.permutation(n)
    n_tr = int(0.7 * n)
    return perm[:n_tr], perm[n_tr:]


def _assign_slots(centroids, points):
    cost = np.square(points[:, :, None, :] - centroids[:, None, :, :]).sum(-1)
    assign = np.full(cost.shape[:2], -1, dtype=np.int64)
    for i in range(cost.shape[0]):
        rows, cols = linear_sum_assignment(cost[i])
        assign[i, rows] = cols
    return assign


def _loc_r2(y, pred):
    """Mean of per-axis R^2. y and pred are (N, 2); axes are not stacked into one target."""
    cols = [float(r2_score(y[:, d], pred[:, d])) for d in range(y.shape[1])]
    return float(np.mean(cols)), cols


def _match_r2(points, centroids, assign, names):
    frame = np.arange(assign.shape[0])
    loc, xy = {}, {}
    for e, name in enumerate(names):
        valid = assign[:, e] >= 0
        pred = centroids[frame[valid], assign[valid, e]]
        loc[name], cols = _loc_r2(points[valid, e], pred)
        xy[name] = {"x": cols[0], "y": cols[1]}
    return loc, xy


def score_spatial_alignment(centroids, mass, projected, entity_names, tr, te, rng, tag, n_shuffle=100):
    """Centroid versus rendered position, both in [-1, 1]. No fitted map."""
    cent_te, proj_te = centroids[te], projected[te]
    per_slot = []
    for k in range(centroids.shape[1]):
        r2, xy = {}, {}
        for e, name in enumerate(entity_names):
            r2[name], cols = _loc_r2(proj_te[:, e], cent_te[:, k])
            xy[name] = {"x": cols[0], "y": cols[1]}
        per_slot.append({"index": k, "r2": r2, "r2_xy": xy, "mass_mean": float(mass[:, k].mean())})

    cent_tr, proj_tr = centroids[tr], projected[tr]
    assign_tr = _assign_slots(cent_tr, proj_tr)
    k = centroids.shape[1]
    modes = np.zeros(len(entity_names), dtype=np.int64)
    for e in range(len(entity_names)):
        used = assign_tr[:, e]
        used = used[used >= 0]
        modes[e] = int(np.bincount(used, minlength=k).argmax()) if len(used) else 0

    fixed, fixed_xy = {}, {}
    for e, name in enumerate(entity_names):
        fixed[name], cols = _loc_r2(proj_te[:, e], cent_te[:, modes[e]])
        fixed_xy[name] = {"x": cols[0], "y": cols[1]}
    oracle, oracle_xy = _match_r2(proj_te, cent_te, _assign_slots(cent_te, proj_te), entity_names)
    samples = {name: [] for name in entity_names}
    for _ in range(n_shuffle):
        proj_shuf = proj_te[rng.permutation(len(te))]
        loc, _ = _match_r2(proj_shuf, cent_te, _assign_slots(cent_te, proj_shuf), entity_names)
        for name in entity_names:
            samples[name].append(loc[name])
    shuffle = {name: float(np.mean(samples[name])) for name in entity_names}
    shuffle_std = {name: float(np.std(samples[name], ddof=1)) for name in entity_names}

    mass_tr = np.asarray(mass, dtype=np.float64)[tr]
    frame = np.arange(len(tr))
    matched_mass = {}
    for e, name in enumerate(entity_names):
        used = assign_tr[:, e] >= 0
        slots = assign_tr[used, e]
        matched_mass[name] = float(mass_tr[frame[used], slots].mean()) if np.any(used) else 0.0

    block = {
        "fixed_slot": {name: int(modes[e]) for e, name in enumerate(entity_names)},
        "fixed_r2": fixed,
        "fixed_xy": fixed_xy,
        "oracle_r2": oracle,
        "oracle_xy": oracle_xy,
        "shuffle_r2": shuffle,
        "shuffle_r2_std": shuffle_std,
        "n_shuffle": int(n_shuffle),
        "matched_mass": matched_mass,
        "per_slot": per_slot,
    }
    print(f"SPATIAL_ALIGN {tag}", flush=True)
    for name in entity_names:
        fx, fy = fixed_xy[name]["x"], fixed_xy[name]["y"]
        print(
            f"  {name} slot={block['fixed_slot'][name]} "
            f"fixed={fixed[name]:.4f} (x={fx:.4f} y={fy:.4f}) "
            f"matched={oracle[name]:.4f} "
            f"shuffle={shuffle[name]:.4f}±{shuffle_std[name]:.4f}",
            flush=True,
        )
    for rec in per_slot:
        parts = " ".join(f"{name}={val:.4f}" for name, val in rec["r2"].items())
        print(f"  slot {rec['index']} cxcy {parts}", flush=True)
    return block


def _to_px(xy, height, width):
    cx, cy = xy
    col = (float(cx) + 1.0) * 0.5 * width - 0.5
    row = (float(cy) + 1.0) * 0.5 * height - 0.5
    return col, row


def save_spatial_overlay(image, centroids, projected, entity_names, path):
    """One frame: mask centroids and rendered object centers on the dataset image."""
    from PIL import Image, ImageDraw

    im = to_hwc(np.asarray(image))
    if im.ndim == 2:
        im = np.repeat(im[..., None], 3, axis=-1)
    if im.shape[-1] == 1:
        im = np.repeat(im, 3, axis=-1)
    if im.dtype != np.uint8:
        scale = 255.0 if float(np.max(im)) <= 1.5 else 1.0
        im = np.clip(im * scale, 0, 255).astype(np.uint8)
    height, width = im.shape[:2]
    canvas = Image.fromarray(im[..., :3])
    draw = ImageDraw.Draw(canvas)
    colors = ((220, 40, 40), (40, 90, 220), (40, 160, 60), (200, 120, 20))
    for e, name in enumerate(entity_names):
        col, row = _to_px(projected[e], height, width)
        color = colors[e % len(colors)]
        r = 7
        draw.ellipse((col - r, row - r, col + r, row + r), outline=color, width=2)
        draw.text((col + 8, row - 8), name, fill=color)
    for k, xy in enumerate(centroids):
        col, row = _to_px(xy, height, width)
        r = 4
        draw.ellipse((col - r, row - r, col + r, row + r), fill=(255, 220, 0), outline=(0, 0, 0))
        draw.text((col + 6, row + 2), str(k), fill=(255, 220, 0))
    canvas.save(path)


_N_SHUFFLE = 100
_PCA_SHOW = (85, 90, 95)


def intrinsic_dim(X: np.ndarray) -> dict:
    """Singular-value effective rank, centered covariance effective rank, and PCA.

    ``effective_rank`` is the entropy of the unsquared singular values of the
    uncentered features. ``cov_effective_rank`` is the entropy of the
    eigenvalues of the centered covariance: ``p_j = σ_j(X_c)^2 / sum_ℓ σ_ℓ(X_c)^2``
    with ``X_c = X - mean(X)``, and no per-coordinate standardization.
    ``total_variance`` is ``||X_c||_F^2 / (n-1)``, the trace of that second moment.
    ``pca[i]`` is the number of components that explain ``(i + 1)`` percent of
    ``total_variance``.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    n = int(X.shape[0])
    centered = X - X.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    var = singular * singular
    total = float(var.sum())
    total_variance = total / max(n - 1, 1)
    if total <= 0.0:
        pca = [0] * 100
        cov_effective_rank = 0.0
    else:
        cum = np.cumsum(var) / total
        n_comp = len(cum)
        pca = []
        for percent in range(1, 101):
            k = int(np.searchsorted(cum, percent / 100.0, side="left"))
            pca.append(n_comp if k >= n_comp else k + 1)
        p = var[var > 0.0] / total
        cov_effective_rank = float(np.exp(-np.sum(p * np.log(p))))
    return {
        "ambient": int(X.shape[1]),
        "n": n,
        "effective_rank": float(effective_rank(torch.as_tensor(X))),
        "cov_effective_rank": cov_effective_rank,
        "total_variance": float(total_variance),
        "pca": pca,
    }


_MLP_HIDDEN = 256
_MLP_EPOCHS = 200
_MLP_BATCH = 128
_MLP_LR = 1e-3
_MLP_WEIGHT_DECAY = 1e-2
_MLP_VAL_FRAC = 0.15
_MLP_PATIENCE = 40


def _pearson(y_true, y_pred):
    if np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
        return None
    return float(pearsonr(y_true, y_pred)[0])


def _fmt_pair(r2, r):
    r_txt = "nan" if r is None else f"{r:.4f}"
    return f"R2={r2:.4f} r={r_txt}"


def score_predictions(y_true, y_pred, names, tag):
    r2s, rs = [], []
    for d, name in enumerate(names):
        yt = y_true[:, d]
        yp = y_pred[:, d]
        r2 = float(r2_score(yt, yp))
        r = _pearson(yt, yp)
        r2s.append(r2)
        rs.append(r)
        print(f"  {tag} {name} {_fmt_pair(r2, r)}", flush=True)
    mean_r2 = float(np.mean(r2s))
    finite = [r for r in rs if r is not None]
    mean_r = float(np.mean(finite)) if finite else None
    print(f"  {tag} MEAN {_fmt_pair(mean_r2, mean_r)}", flush=True)
    return {
        "r2": dict(zip(names, r2s)),
        "r2_mean": mean_r2,
        "r": dict(zip(names, rs)),
        "r_mean": mean_r,
    }


def fit_probes(Z, Y, tr, te, alpha, names, tag, header):
    print(header, flush=True)
    pred = np.empty((len(te), Y.shape[1]), dtype=np.float64)
    for d in range(Y.shape[1]):
        pred[:, d] = Ridge(alpha=alpha).fit(Z[tr], Y[tr, d]).predict(Z[te])
    out = score_predictions(Y[te], pred, names, tag)
    out["latent_dim"] = int(Z.shape[1])
    return out


def fit_mlp_probe(Z, Y, tr, te, names, tag, header, seed, device):
    """One hidden layer, width 64, GELU. Declared probe, not a paper setting."""
    print(header, flush=True)
    n_tr = len(tr)
    order = np.random.default_rng(int(seed)).permutation(n_tr)
    n_val = min(max(int(round(_MLP_VAL_FRAC * n_tr)), 1), n_tr - 1)
    val_idx = tr[order[:n_val]]
    fit_idx = tr[order[n_val:]]
    x_fit = np.asarray(Z[fit_idx], dtype=np.float32)
    y_fit = np.asarray(Y[fit_idx], dtype=np.float32)
    x_mu = x_fit.mean(0, keepdims=True)
    x_std = np.maximum(x_fit.std(0, keepdims=True), 1e-6)
    y_mu = y_fit.mean(0, keepdims=True)
    y_std = np.maximum(y_fit.std(0, keepdims=True), 1e-6)

    def norm_x(idx):
        return (np.asarray(Z[idx], dtype=np.float32) - x_mu) / x_std

    torch.manual_seed(int(seed))
    net = torch.nn.Sequential(
        torch.nn.Linear(x_fit.shape[1], _MLP_HIDDEN),
        torch.nn.GELU(),
        torch.nn.Linear(_MLP_HIDDEN, Y.shape[1]),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=_MLP_LR, weight_decay=_MLP_WEIGHT_DECAY)
    xt = torch.as_tensor(norm_x(fit_idx), device=device)
    yt = torch.as_tensor((y_fit - y_mu) / y_std, device=device)
    xv = torch.as_tensor(norm_x(val_idx), device=device)
    yv = torch.as_tensor((np.asarray(Y[val_idx], dtype=np.float32) - y_mu) / y_std, device=device)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0
    n = xt.shape[0]
    for epoch in range(_MLP_EPOCHS):
        net.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, _MLP_BATCH):
            idx = perm[start : start + _MLP_BATCH]
            pred = net(xt[idx])
            loss = torch.mean(torch.square(pred - yt[idx]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            val_loss = float(torch.mean(torch.square(net(xv) - yv)))
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            stale = 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            stale += 1
            if stale >= _MLP_PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.inference_mode():
        pred_te = net(torch.as_tensor(norm_x(te), device=device)).detach().cpu().numpy()
        pred_fit = net(xt).detach().cpu().numpy()
    pred_te = pred_te * y_std + y_mu
    pred_fit = pred_fit * y_std + y_mu
    out = score_predictions(Y[te], pred_te, names, tag)
    fit_r2s, fit_rs = [], []
    y_fit64 = np.asarray(Y[fit_idx])
    for d in range(Y.shape[1]):
        fit_r2s.append(float(r2_score(y_fit64[:, d], pred_fit[:, d])))
        fit_rs.append(_pearson(y_fit64[:, d], pred_fit[:, d]))
    fit_r = [r for r in fit_rs if r is not None]
    out["fit_r2_mean"] = float(np.mean(fit_r2s))
    out["fit_r_mean"] = float(np.mean(fit_r)) if fit_r else None
    out["latent_dim"] = int(Z.shape[1])
    out["hidden"] = _MLP_HIDDEN
    out["activation"] = "gelu"
    out["epochs"] = _MLP_EPOCHS
    out["best_epoch"] = int(best_epoch + 1)
    out["stopped_epoch"] = int(epoch + 1)
    out["batch"] = _MLP_BATCH
    out["lr"] = _MLP_LR
    out["weight_decay"] = _MLP_WEIGHT_DECAY
    print(
        f"  {tag} FIT {_fmt_pair(out['fit_r2_mean'], out['fit_r_mean'])} "
        f"best_epoch={out['best_epoch']} stopped={out['stopped_epoch']} "
        f"hidden={_MLP_HIDDEN} batch={_MLP_BATCH} wd={_MLP_WEIGHT_DECAY}",
        flush=True,
    )
    return out


def clip_tensor(frames, tf) -> torch.Tensor:
    fr = frames.detach().cpu().numpy() if torch.is_tensor(frames) else np.asarray(frames)
    if fr.ndim == 3:
        fr = fr[None]
    return torch.stack([tf(to_hwc(im)) for im in fr])


def probe_actions(model, state_ds, dataset_name, cache_dir, dataset_cfg, tf, device, rng, args):
    """Action-transition probes on consecutive frames."""
    h5 = getattr(state_ds, "h5_file", None)
    if h5 is not None and "action" not in h5:
        print("ACTION_PROBE skipped (no action column)", flush=True)
        return None

    frameskip = int(dataset_cfg.get("frameskip", 5))
    pair_ds = swm.data.load_dataset(
        dataset_name,
        transform=None,
        cache_dir=cache_dir,
        num_steps=2,
        frameskip=frameskip,
        keys_to_load=["pixels", "action"],
    )
    n_total = len(pair_ds)
    idx = np.sort(rng.choice(n_total, size=min(args.n, n_total), replace=False))

    emb_parts, slot_parts, act_parts = [], [], []
    bs = 64
    with torch.inference_mode():
        for i in range(0, len(idx), bs):
            frames, actions = [], []
            for j in idx[i : i + bs]:
                row = pair_ds[int(j)]
                frames.append(clip_tensor(row["pixels"], tf))
                act = row["action"]
                act = act.numpy() if torch.is_tensor(act) else np.asarray(act)
                actions.append(
                    np.nan_to_num(np.asarray(act, dtype=np.float32)).reshape(pair_ds.num_steps, -1)
                )
            acts_t = torch.as_tensor(np.stack(actions), device=device)
            temporal = getattr(getattr(model, "encoder", None), "temporal_recurrence", False)
            emb, slots, _ = extract_latents(
                model,
                torch.stack(frames).to(device),
                acts_t if temporal else None,
            )
            if emb is not None:
                emb_parts.append(emb.float().cpu().numpy())
            if slots is not None:
                slot_parts.append(slots.float().cpu().numpy())
            act_parts.append(np.stack(actions)[:, 0])

    A = np.concatenate(act_parts, 0).astype(np.float64)
    emb_np = np.concatenate(emb_parts, 0).astype(np.float64) if emb_parts else None
    slots_np = np.concatenate(slot_parts, 0).astype(np.float64) if slot_parts else None
    n = len(A)
    tr, te = split_indices(n, rng)
    names = [f"action[{d}]" for d in range(A.shape[1])]
    print(
        f"ACTION_PROBE frameskip={frameskip} n={n} action_dim={A.shape[1]}",
        flush=True,
    )
    payload = {"frameskip": frameskip, "n": int(n), "n_test": int(len(te))}

    def add(key, Z, tag):
        payload[key] = fit_probes(
            Z, A, tr, te, args.alpha, names, tag, f"action {key} latent_dim={Z.shape[1]}"
        )

    if emb_np is not None:
        add("emb", np.concatenate([emb_np[:, 0], emb_np[:, 1]], axis=-1), "PROBE_ACTION_EMB_R2")
    if slots_np is not None:
        add(
            "slots_mean",
            np.concatenate([slots_np[:, 0].mean(1), slots_np[:, 1].mean(1)], axis=-1),
            "PROBE_ACTION_SLOTS_MEAN_R2",
        )
        add(
            "slots_concat",
            np.concatenate(
                [slots_np[:, 0].reshape(n, -1), slots_np[:, 1].reshape(n, -1)],
                axis=-1,
            ),
            "PROBE_ACTION_SLOTS_CONCAT_R2",
        )
        per_slot = []
        for k in range(slots_np.shape[2]):
            rec = fit_probes(
                np.concatenate([slots_np[:, 0, k], slots_np[:, 1, k]], axis=-1),
                A,
                tr,
                te,
                args.alpha,
                names,
                f"PROBE_ACTION_SLOT_{k}_R2",
                f"action slot {k} latent_dim={slots_np.shape[-1] * 2}",
            )
            rec["index"] = k
            per_slot.append(rec)
        payload["per_slot"] = per_slot
    return payload


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", required=True, help="weights_epoch_N.pt, relative to $STABLEWM_HOME/checkpoints")
    ap.add_argument("--dataset", default=None, help="Override; default from ckpt config.yaml")
    ap.add_argument("--state-key", default=None, help="Override privileged column (otherwise inferred)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--slot-agg", choices=["concat", "mean"], default="concat")
    ap.add_argument("--out", default=None, help="JSON dump path (default outputs/probe/<run>/<ckpt>.json)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = resolve_weights(args.policy)
    ckpt_dir = weights.parent
    encoder_weights = weights
    train_cfg = load_train_yaml(ckpt_dir)
    data_cfg = train_cfg.get("data", {}) if isinstance(train_cfg.get("data"), dict) else {}
    dataset_cfg = data_cfg.get("dataset", {}) if isinstance(data_cfg.get("dataset"), dict) else {}

    dataset_name = args.dataset or dataset_cfg.get("name")
    if not dataset_name:
        raise SystemExit("Provide --dataset or a config.yaml with data.dataset.name next to the ckpt")
    kind_of(dataset_name)
    targets = infer_targets(dataset_name, args.state_key)
    state_keys = [k for k, _ in targets]

    cfg_json = ckpt_dir / "config.json"
    model_cfg = load_model_cfg(cfg_json) if cfg_json.is_file() else {}
    img_size = infer_img_size(model_cfg, train_cfg, args.img_size)
    if cfg_json.is_file():
        model, _ = instantiate_frozen(model_cfg, encoder_weights, device)
    else:
        model = swm.wm.utils.load_pretrained(args.policy)
        model = model.to(device).eval()
        model.requires_grad_(False)
    kind = type(model).__name__

    cache_dir = args.cache_dir or os.environ.get("LOCAL_DATASET_DIR", None)
    ds = swm.data.load_dataset(
        dataset_name,
        transform=None,
        cache_dir=cache_dir,
        num_steps=1,
        frameskip=1,
        keys_to_load=["pixels", *state_keys],
        keys_to_cache=state_keys,
    )
    n_total = len(ds)
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(n_total, size=min(args.n, n_total), replace=False))
    rows = ds.get_row_data([int(i) for i in idx])
    pixels = squeeze_time(np.asarray(rows["pixels"]))

    ys, names = [], []
    for key, labels in targets:
        y = squeeze_time(np.asarray(rows[key], dtype=np.float64))
        y, labels = apply_target_columns(y, labels, key)
        ys.append(y)
        names.extend(labels)
    Y = np.concatenate(ys, 1)

    tf = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )

    emb_parts, slot_parts = [], []
    cent_parts, mass_parts = [], []
    bs = 64
    with torch.inference_mode():
        for i in range(0, len(pixels), bs):
            ims = [tf(to_hwc(im)) for im in pixels[i : i + bs]]
            t = torch.stack(ims).unsqueeze(1).to(device)
            emb, slots, masks = extract_latents(model, t)
            if emb is not None:
                emb_parts.append(emb[:, 0].float().cpu().numpy())
            if slots is not None:
                slot_parts.append(slots[:, 0].float().cpu().numpy())
            if masks is None:
                continue
            q, mass, _ = slot_spatial_descriptor(masks)
            cent_parts.append(q[:, 0, :, :2].float().cpu().numpy())
            mass_parts.append(mass[:, 0].float().cpu().numpy())
    emb_np = np.concatenate(emb_parts, 0).astype(np.float64) if emb_parts else None
    slots_np = np.concatenate(slot_parts, 0).astype(np.float64) if slot_parts else None

    views = {}
    if emb_np is not None:
        views["emb"] = emb_np
    elif slots_np is not None:
        views["emb"] = pool_slots(slots_np, args.slot_agg)
    if emb_np is not None and slots_np is not None:
        views["slots"] = pool_slots(slots_np, args.slot_agg)

    n = len(views["emb"])
    tr, te = split_indices(n, rng)

    print(
        f"POLICY {args.policy} | kind={kind} dataset={dataset_name} img_size={img_size} "
        f"n={n} state_dim={Y.shape[1]}",
        flush=True,
    )
    probed = {}
    for key in ("emb", "slots"):
        if key not in views:
            continue
        Z = views[key]
        tag = "PROBE_R2" if key == "emb" else "PROBE_SLOTS_R2"
        extra = f" slot_agg={args.slot_agg}" if key == "slots" else ""
        probed[key] = fit_probes(
            Z, Y, tr, te, args.alpha, names, tag, f"{key} linear latent_dim={Z.shape[1]}{extra}"
        )
        mlp_tag = "PROBE_MLP_R2" if key == "emb" else "PROBE_SLOTS_MLP_R2"
        probed[key]["mlp"] = fit_mlp_probe(
            Z,
            Y,
            tr,
            te,
            names,
            mlp_tag,
            f"{key} mlp hidden={_MLP_HIDDEN} latent_dim={Z.shape[1]}{extra}",
            args.seed,
            device,
        )

    per_slot = []
    if slots_np is not None:
        for k in range(slots_np.shape[1]):
            Z = slots_np[:, k]
            rec = fit_probes(
                Z, Y, tr, te, args.alpha, names, f"PROBE_SLOT_{k}_R2", f"slot {k} linear latent_dim={Z.shape[1]}"
            )
            rec["mlp"] = fit_mlp_probe(
                Z,
                Y,
                tr,
                te,
                names,
                f"PROBE_SLOT_{k}_MLP_R2",
                f"slot {k} mlp hidden={_MLP_HIDDEN} latent_dim={Z.shape[1]}",
                args.seed,
                device,
            )
            rec["index"] = k
            per_slot.append(rec)

    intrinsic = {}
    if emb_np is not None:
        intrinsic["emb"] = intrinsic_dim(emb_np)
    if slots_np is not None:
        intrinsic["slots"] = intrinsic_dim(slots_np.reshape(slots_np.shape[0], -1))
        per_id = []
        for k in range(slots_np.shape[1]):
            rec = intrinsic_dim(slots_np[:, k])
            rec["index"] = k
            per_id.append(rec)
        intrinsic["per_slot"] = per_id
    if intrinsic:
        print("INTRINSIC_DIM", flush=True)
        for key in ("emb", "slots"):
            rec = intrinsic.get(key)
            if rec is None:
                continue
            pca = " ".join(f"pca{level}={rec['pca'][level - 1]}" for level in _PCA_SHOW)
            print(
                f"  {key} effective_rank={rec['effective_rank']:.4f} "
                f"cov_effective_rank={rec['cov_effective_rank']:.4f} "
                f"total_variance={rec['total_variance']:.4g} "
                f"{pca} ambient={rec['ambient']}",
                flush=True,
            )
        for rec in intrinsic.get("per_slot", []):
            pca = " ".join(f"pca{level}={rec['pca'][level - 1]}" for level in _PCA_SHOW)
            print(
                f"  slot {rec['index']} effective_rank={rec['effective_rank']:.4f} "
                f"cov_effective_rank={rec['cov_effective_rank']:.4f} "
                f"total_variance={rec['total_variance']:.4g} "
                f"{pca} ambient={rec['ambient']}",
                flush=True,
            )

    spatial_align = None
    if cent_parts:
        centroids = np.concatenate(cent_parts, 0).astype(np.float64)
        mass = np.concatenate(mass_parts, 0).astype(np.float64)
        if len(centroids) == n:
            projected_map = project_state(dataset_name, names, Y)
            entity_names = list(projected_map)
            projected = np.stack([projected_map[name] for name in entity_names], axis=1)
            spatial_align = {
                "mask": score_spatial_alignment(
                    centroids,
                    mass,
                    projected,
                    entity_names,
                    tr,
                    te,
                    np.random.default_rng(args.seed),
                    "mask",
                )
            }
            example = int(te[0])
            spatial_align["mask"]["example_index"] = example
        else:
            print(
                f"SPATIAL_ALIGN skipped (centroids {len(centroids)} != n {n})",
                flush=True,
            )

    action_payload = probe_actions(
        model,
        ds,
        dataset_name,
        cache_dir,
        dataset_cfg,
        tf,
        device,
        rng,
        args,
    )

    out = Path(args.out) if args.out else Path("outputs/probe") / weights.parent.name / f"{weights.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    emb = probed["emb"]
    payload = {
        "policy": args.policy,
        "weights": str(weights),
        "kind": kind,
        "dataset": dataset_name,
        "img_size": img_size,
        "n": n,
        "latent_dim": emb["latent_dim"],
        "slot_agg": args.slot_agg,
        "r2": emb["r2"],
        "r2_mean": emb["r2_mean"],
        "r": emb["r"],
        "r_mean": emb["r_mean"],
        "mlp": emb["mlp"],
    }
    if "slots" in probed:
        payload["slots"] = {**probed["slots"], "slot_agg": args.slot_agg}
    if per_slot:
        payload["per_slot"] = per_slot
    if intrinsic:
        payload["intrinsic_dim"] = intrinsic
    if spatial_align is not None:
        frames_path = out.with_name(out.stem + "_spatial.npz")
        overlay_path = out.with_name(out.stem + "_spatial.png")
        np.savez(
            frames_path,
            centroids=centroids,
            projected=projected,
            mass=mass,
            tr=np.asarray(tr, dtype=np.int64),
            te=np.asarray(te, dtype=np.int64),
            entity_names=np.asarray(entity_names),
        )
        save_spatial_overlay(
            pixels[int(te[0])],
            centroids[int(te[0])],
            projected[int(te[0])],
            entity_names,
            overlay_path,
        )
        spatial_align["mask"]["frames"] = frames_path.name
        spatial_align["mask"]["overlay"] = overlay_path.name
        payload["spatial_align"] = spatial_align
    if action_payload is not None:
        payload["action"] = action_payload
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
