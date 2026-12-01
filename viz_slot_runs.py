"""Slot attention masks of several runs on the same dataset clips.

Draws K clips from the dataset with a fixed seed. The draw depends only on the
dataset, --seed, --clip-length, and --frameskip, so every run sees the same
observations, also across separate invocations. Each clip gets one PNG:

    obs                    dataset frames
    <run> agg              all slots as a color overlay
    <run> s<i>             one row per slot

for every run. Columns are time steps (--layout time) or
[obs, agg, slot 0, ...] with one row per run and time step (--layout slots).
Clips are encoded as sequences, so a temporal encoder carries slots across
frames.

Slot indices of independent runs need not correspond. With --align (default),
all runs are aligned jointly: soft mask IoU (pooled over every sampled frame) is computed
for every run pair, and per-run slot orders are chosen to maximise the summed IoU of slots
sharing a display position over all pairs (Hungarian coordinate ascent, restarted from each
run). No run is privileged. This only orders the display; nothing is
fed back into the model. Tiles show the run's own slot index in the corner,
and alignment.json keeps the permutations and IoU matrices.

    python viz_slot_runs.py --runs GOLeWM-pusht-4slots-s3072 GOLeWM-pusht-4slots-s3073 GOLeWM-pusht-4slots-s3074
    python viz_slot_runs.py --runs a b c --labels seed0 seed1 seed2 --clip-length 1 --layout slots
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from torchvision.transforms import v2 as transforms

from golewm.loading import instantiate_frozen, load_model_cfg, load_train_yaml, resolve_weights
from golewm.savi.visualizations import create_segmentation_overlay
from golewm.utils import infer_img_size, to_hwc

GAP = 3
GROUP_GAP = 12
ALIGN_RES = 64


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run names under $STABLEWM_HOME/checkpoints (last epoch) or .pt paths")
    p.add_argument("--labels", nargs="+", default=None, help="display names, one per run")
    p.add_argument("--dataset", default=None, help="data.dataset.name of the runs if omitted")
    p.add_argument("--frameskip", type=int, default=None, help="data.dataset.frameskip of the first run if omitted")
    p.add_argument("--clip-length", type=int, default=4, help="frames per sample")
    p.add_argument("--k", type=int, default=32, help="number of sampled clips")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--img-size", type=int, default=None, help="encoder input size; per-run checkpoint value if omitted")
    p.add_argument("--viz-size", type=int, default=None, help="tile side in pixels; native frame size if omitted")
    p.add_argument("--mask-mode", choices=["raw", "sharp"], default="raw", help="raw: per-pixel slot weights; sharp: winner-take-all slot colors")
    p.add_argument("--slot-style", choices=["overlay", "alpha"], default="overlay", help="overlay: slot color on gray; alpha: frame faded to white outside the mask")
    p.add_argument("--layout", choices=["time", "slots"], default="time")
    p.add_argument("--align", action=argparse.BooleanOptionalAction, default=True, help="reorder slots to the first run for display")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--cache-dir", default=None, help="dataset root; $STABLEWM_HOME if omitted")
    p.add_argument("--out", default=None, help="output dir; outputs/slot_runs/<base-run>_<dataset>_seed<seed>_T<T> if omitted")
    return p.parse_args()


def base_run_name(weights: list[Path]) -> str:
    """Shared prefix of the run dir names with the -s<seed> suffix dropped."""
    names = [re.sub(r"-s\d+$", "", w.parent.name) for w in weights]
    return os.path.commonprefix(names).rstrip("-_")


def resolve_run(name: str) -> Path:
    """Run name -> last weights_epoch_*.pt (or predictor_epoch_*.pt); paths pass through."""
    if name.endswith(".pt") or Path(name).expanduser().is_file():
        return resolve_weights(name)
    ckpt_dir = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints")) / name.rstrip("/")
    if not ckpt_dir.is_dir():
        raise SystemExit(f"checkpoint dir not found: {ckpt_dir}")
    for prefix in ("weights_epoch_", "predictor_epoch_"):
        found = []
        for f in ckpt_dir.glob(f"{prefix}*.pt"):
            m = re.fullmatch(rf"{prefix}(\d+)\.pt", f.name)
            if m:
                found.append((int(m.group(1)), f))
        if found:
            return max(found)[1].resolve()
    raise SystemExit(f"no weights_epoch_*.pt or predictor_epoch_*.pt in {ckpt_dir}")


def run_meta(weights: Path) -> dict:
    train_cfg = load_train_yaml(weights.parent)
    data = train_cfg.get("data") if isinstance(train_cfg.get("data"), dict) else {}
    ds = data.get("dataset") if isinstance(data.get("dataset"), dict) else {}
    fs = ds.get("frameskip")
    return {
        "train_cfg": train_cfg,
        "dataset": ds.get("name"),
        "frameskip": int(fs) if isinstance(fs, (int, str)) and str(fs).isdigit() else None,
    }


def sample_clips(dataset, k: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(dataset), size=min(k, len(dataset)), replace=False))
    clips = []
    for i in idx:
        ep, start = dataset.clip_indices[int(i)]
        row = dataset[int(i)]
        frames = row["pixels"]
        frames = frames.detach().cpu().numpy() if torch.is_tensor(frames) else np.asarray(frames)
        if frames.ndim == 3:
            frames = frames[None]
        frames = np.stack([to_uint8(to_hwc(f)) for f in frames])
        clips.append({"index": int(i), "episode": int(ep), "start": int(start), "frames": frames})
    return clips


def to_uint8(im: np.ndarray) -> np.ndarray:
    im = np.asarray(im)
    if im.dtype != np.uint8:
        scale = 255.0 if np.nanmax(im) <= 1.5 else 1.0
        im = np.clip(im * scale, 0, 255).astype(np.uint8)
    if im.shape[-1] == 1:
        im = np.repeat(im, 3, axis=-1)
    return im


@torch.no_grad()
def encode_masks(weights: Path, clips, img_size_override, batch_size, device):
    """Per clip slot masks (T, S, h, w), normalized over slots."""
    meta = run_meta(weights)
    cfg_json = weights.parent / "config.json"
    if not cfg_json.is_file():
        raise SystemExit(f"missing {cfg_json}")
    model_cfg = load_model_cfg(cfg_json)
    img_size = infer_img_size(model_cfg, meta["train_cfg"], img_size_override)
    model, _ = instantiate_frozen(model_cfg, weights, device)
    tf = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )
    out = []
    for b in range(0, len(clips), batch_size):
        batch = torch.stack(
            [torch.stack([tf(f) for f in clip["frames"]]) for clip in clips[b : b + batch_size]]
        ).to(device)
        enc = model.encode({"pixels": batch})
        if "slot_masks" not in enc:
            raise SystemExit(f"{weights} is not object-centric (no slot_masks)")
        m = enc["slot_masks"].float()  # (B, T, S, 1, h, w)
        m = m.squeeze(3)
        m = m / m.sum(dim=2, keepdim=True).clamp(min=1e-8)
        out.extend(m.cpu().numpy().astype(np.float32))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out, img_size


def upsample(masks: np.ndarray, size: int) -> torch.Tensor:
    """(T, S, h, w) -> (T, S, size, size), still summing to 1 over S."""
    t = torch.from_numpy(masks)
    up = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False).clamp(min=0)
    return up / up.sum(dim=1, keepdim=True).clamp(min=1e-8)


def soft_iou_matrix(ref, other) -> np.ndarray:
    """Soft IoU between every ref slot and every other slot, pooled over all clips and frames."""
    s_ref, s_oth = ref[0].shape[1], other[0].shape[1]
    inter = np.zeros((s_ref, s_oth))
    union = np.zeros((s_ref, s_oth))
    for a, b in zip(ref, other):
        a = upsample(a, ALIGN_RES).transpose(0, 1).reshape(s_ref, 1, -1)
        b = upsample(b, ALIGN_RES).transpose(0, 1).reshape(1, s_oth, -1)
        inter += torch.minimum(a, b).sum(-1).double().numpy()
        union += torch.maximum(a, b).sum(-1).double().numpy()
    return inter / np.maximum(union, 1e-8)


def _joint_score(pair_iou, perms) -> float:
    """Sum over run pairs and aligned positions of the IoU between the slots placed there."""
    total = 0.0
    for (i, j), m in pair_iou.items():
        total += m[perms[i], perms[j]].sum()
    return total


def _refine(pair_iou, perms, n_runs, n_pad):
    """Coordinate ascent: re-solve one run's assignment (Hungarian) given the others, until stable."""
    perms = [p.copy() for p in perms]
    score = _joint_score(pair_iou, perms)
    for _ in range(100):
        for i in range(n_runs):
            gain = np.zeros((n_pad, n_pad))  # [own slot c, position k]
            for j in range(n_runs):
                if j == i:
                    continue
                m = pair_iou[(i, j)] if i < j else pair_iou[(j, i)].T
                gain += m[:, perms[j]]
            rows, cols = linear_sum_assignment(-gain)
            new = np.empty(n_pad, dtype=int)
            new[cols] = rows
            perms[i] = new
        new_score = _joint_score(pair_iou, perms)
        if new_score <= score + 1e-12:
            break
        score = new_score
    return perms, score


def align(all_masks):
    """Joint alignment of all runs: one display order per run (aligned slot -> own slot, -1 = empty).

    Soft IoU is computed for every run pair; the orders maximise the summed IoU of slots sharing a
    position over all pairs. Slot counts may differ: runs are padded with zero-IoU dummies.
    """
    n_runs = len(all_masks)
    sizes = [m[0].shape[1] for m in all_masks]
    n_pad = max(sizes)
    ious = {}
    pair_iou = {}
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            iou = soft_iou_matrix(all_masks[i], all_masks[j])
            ious[(i, j)] = iou
            padded = np.zeros((n_pad, n_pad))
            padded[: sizes[i], : sizes[j]] = iou
            pair_iou[(i, j)] = padded

    best_perms, best_score = None, -1.0
    for ref in range(n_runs):  # start from each run as reference, keep the best local optimum
        perms = []
        for i in range(n_runs):
            if i == ref:
                perms.append(np.arange(n_pad))
                continue
            m = pair_iou[(ref, i)] if ref < i else pair_iou[(i, ref)].T
            rows, cols = linear_sum_assignment(-m)  # rows: ref slot, cols: own slot
            perm = np.empty(n_pad, dtype=int)
            perm[rows] = cols
            perms.append(perm)
        perms, score = _refine(pair_iou, perms, n_runs, n_pad)
        if score > best_score + 1e-12:
            best_perms, best_score = perms, score

    orders = [[int(c) if c < sizes[i] else -1 for c in best_perms[i]] for i in range(n_runs)]
    pairs = []
    for (i, j), iou in ious.items():
        matched = [
            float(iou[orders[i][k], orders[j][k]])
            for k in range(n_pad)
            if orders[i][k] >= 0 and orders[j][k] >= 0
        ]
        pairs.append(
            {
                "a": i,
                "b": j,
                "iou": iou.round(4).tolist(),
                "matched_iou": [round(v, 4) for v in matched],
                "mean_matched_iou": round(float(np.mean(matched)), 4) if matched else 0.0,
            }
        )
    return orders, {"joint_score": round(float(best_score), 4), "pairs": pairs}


def sharpen(up: torch.Tensor) -> torch.Tensor:
    hard = torch.zeros_like(up)
    hard.scatter_(1, up.argmax(dim=1, keepdim=True), 1.0)
    mixed = 0.55 * hard + 0.45 * up
    return mixed / mixed.sum(dim=1, keepdim=True).clamp(min=1e-8)


def frames_tensor(frames: np.ndarray, size: int) -> torch.Tensor:
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False).clamp(0, 1)


def to_img(x: torch.Tensor) -> np.ndarray:
    return (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)


def font(size: int):
    try:
        import matplotlib.font_manager as fm

        return ImageFont.truetype(fm.findfont(fm.FontProperties(family="DejaVu Sans")), size)
    except Exception:
        return ImageFont.load_default()


def tag(tile: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(tile)
    draw = ImageDraw.Draw(img)
    f = font(max(9, tile.shape[0] // 10))
    draw.text((3, 2), text, fill=(255, 255, 255), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(img)


def render_run(rgb, masks, order, n_colors, args, own_index):
    """rgb (T, 3, V, V); masks (T, S, h, w). Returns agg tiles [T] and slot tiles [n_aligned][T] (None = empty)."""
    t = rgb.shape[0]
    up = upsample(masks, args.viz_size)
    if args.mask_mode == "sharp":
        up = sharpen(up)
    v = args.viz_size
    shown = torch.zeros(t, n_colors, 1, v, v)
    for slot, own in enumerate(order):
        if own >= 0:
            shown[:, slot, 0] = up[:, own]
    agg = create_segmentation_overlay(rgb, shown)
    agg_tiles = [to_img(agg[i]) for i in range(t)]
    slot_tiles = []
    for slot, own in enumerate(order):
        if own < 0:
            slot_tiles.append([None] * t)
            continue
        if args.slot_style == "overlay":
            single = torch.zeros_like(shown)
            single[:, slot] = shown[:, slot]
            painted = create_segmentation_overlay(rgb, single)
        else:
            m = shown[:, slot]
            painted = rgb * m + (1 - m)
        tiles = [to_img(painted[i]) for i in range(t)]
        if own_index:
            tiles = [tag(x, f"s{own}") for x in tiles]
        slot_tiles.append(tiles)
    return agg_tiles, slot_tiles


def grid(rows, row_labels, col_labels, group_starts, tile):
    """rows: list of lists of HWC tiles or None. Labels on the left and top."""
    f = font(max(11, tile // 9))
    label_w = max(int(f.getlength(s)) for s in row_labels) + 10
    head_h = (f.size + 8) if col_labels else 0
    n_cols = max(len(r) for r in rows)
    height = head_h + len(rows) * tile + (len(rows) - 1) * GAP + GROUP_GAP * sum(1 for g in group_starts if g > 0)
    width = label_w + n_cols * tile + (n_cols - 1) * GAP
    canvas = Image.new("RGB", (width + width % 2, height + height % 2), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for c, text in enumerate(col_labels or []):
        x = label_w + c * (tile + GAP) + tile // 2
        draw.text((x, head_h // 2), text, fill=(0, 0, 0), font=f, anchor="mm")
    y = head_h
    for r, (row, text) in enumerate(zip(rows, row_labels)):
        if r and r in group_starts:
            y += GROUP_GAP
        draw.text((label_w - 6, y + tile // 2), text, fill=(0, 0, 0), font=f, anchor="rm")
        for c, im in enumerate(row):
            x = label_w + c * (tile + GAP)
            if im is None:
                draw.rectangle([x, y, x + tile - 1, y + tile - 1], fill=(235, 235, 235))
            else:
                canvas.paste(Image.fromarray(im), (x, y))
        y += tile + GAP
    return canvas


def compose(clip, per_run, labels, n_aligned, args, frameskip):
    obs = [to_img(x) for x in frames_tensor(clip["frames"], args.viz_size)]
    t = len(obs)
    times = [f"t+{i * frameskip}" for i in range(t)]
    rows, names, groups = [], [], []
    if args.layout == "time":
        rows.append(obs)
        names.append("obs")
        for label, (agg, slots) in zip(labels, per_run):
            groups.append(len(rows))
            rows.append(agg)
            names.append(f"{label} agg")
            for i in range(n_aligned):
                rows.append(slots[i] if i < len(slots) else [None] * t)
                names.append(f"{label} slot {i}")
        cols = times
    else:
        for label, (agg, slots) in zip(labels, per_run):
            groups.append(len(rows))
            for ti in range(t):
                row = [obs[ti], agg[ti]]
                row += [slots[i][ti] if i < len(slots) else None for i in range(n_aligned)]
                rows.append(row)
                names.append(f"{label} {times[ti]}" if t > 1 else label)
        cols = ["obs", "agg"] + [f"slot {i}" for i in range(n_aligned)]
    return grid(rows, names, cols, groups, args.viz_size)


def main():
    args = parse_args()
    labels = args.labels or None
    if labels is not None and len(labels) != len(args.runs):
        raise SystemExit("--labels needs one name per run")
    weights = [resolve_run(r) for r in args.runs]
    metas = [run_meta(w) for w in weights]
    labels = labels or [w.parent.name for w in weights]

    dataset_name = args.dataset
    if dataset_name is None:
        names = {m["dataset"] for m in metas}
        if None in names or len(names) != 1:
            raise SystemExit(f"runs disagree on or lack data.dataset.name ({sorted(map(str, names))}); pass --dataset")
        dataset_name = names.pop()
    frameskip = args.frameskip or metas[0]["frameskip"] or 5

    cache_dir = args.cache_dir or os.environ.get("LOCAL_DATASET_DIR", None)
    dataset = swm.data.load_dataset(
        dataset_name,
        transform=None,
        cache_dir=cache_dir,
        num_steps=int(args.clip_length),
        frameskip=int(frameskip),
        keys_to_load=["pixels"],
    )
    clips = sample_clips(dataset, int(args.k), int(args.seed))
    if args.viz_size is None:
        args.viz_size = int(max(clips[0]["frames"].shape[1:3]))
    print(f"viz_size={args.viz_size}", flush=True)
    print(f"dataset={dataset_name} frameskip={frameskip} clips={len(clips)} T={args.clip_length} seed={args.seed}", flush=True)

    stem = Path(str(dataset_name)).stem
    base = base_run_name(weights)
    prefix = f"{base}_" if base else ""
    out_dir = Path(args.out or f"outputs/slot_runs/{prefix}{stem}_seed{args.seed}_T{args.clip_length}")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_masks, img_sizes = [], []
    for run, w, label in zip(args.runs, weights, labels):
        masks, img_size = encode_masks(w, clips, args.img_size, int(args.batch_size), device)
        print(f"run={run} weights={w} img_size={img_size} slots={masks[0].shape[1]}", flush=True)
        all_masks.append(masks)
        img_sizes.append(img_size)
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        np.savez_compressed(out_dir / f"masks_{safe}.npz", masks=np.stack(masks).astype(np.float16))

    if args.align and len(all_masks) > 1:
        orders, report = align(all_masks)
    else:
        orders = [list(range(m[0].shape[1])) for m in all_masks]
        report = {"joint_score": None, "pairs": []}
    n_aligned = max(len(o) for o in orders)
    for label, order in zip(labels, orders):
        print(f"align {label}: order={order}", flush=True)
    for rep in report["pairs"]:
        print(f"  {labels[rep['a']]} ~ {labels[rep['b']]}: mean matched soft IoU={rep['mean_matched_iou']}", flush=True)

    (out_dir / "samples.json").write_text(
        json.dumps(
            {
                "dataset": dataset_name,
                "frameskip": int(frameskip),
                "clip_length": int(args.clip_length),
                "seed": int(args.seed),
                "samples": [{k: c[k] for k in ("index", "episode", "start")} for c in clips],
            },
            indent=1,
        )
    )
    (out_dir / "alignment.json").write_text(
        json.dumps(
            {
                "aligned": bool(args.align and len(all_masks) > 1),
                "joint_score": report["joint_score"],
                "runs": [
                    {"label": l, "run": r, "weights": str(w), "img_size": s, "order": o}
                    for l, r, w, s, o in zip(labels, args.runs, weights, img_sizes, orders)
                ],
                "pairs": [dict(rep, a=labels[rep["a"]], b=labels[rep["b"]]) for rep in report["pairs"]],
                "note": "order[i] is the run's own slot shown at aligned position i; -1 is empty",
            },
            indent=1,
        )
    )

    show_own = bool(args.align and len(all_masks) > 1)
    for n, clip in enumerate(clips):
        rgb = frames_tensor(clip["frames"], args.viz_size)
        per_run = [
            render_run(rgb, masks[n], order, n_aligned, args, show_own)
            for masks, order in zip(all_masks, orders)
        ]
        panel = compose(clip, per_run, labels, n_aligned, args, frameskip)
        path = out_dir / f"{n:02d}_ep{clip['episode']}_t{clip['start']}.png"
        panel.save(path)
    print(f"saved {len(clips)} panels to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
