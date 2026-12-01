"""JEPA Implementation"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn


def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v

def slot_pairwise_cos(slots: torch.Tensor) -> torch.Tensor:
    """Mean off-diagonal cosine similarity between slots. slots: (*batch, K, D)."""
    K = slots.size(-2)
    s = F.normalize(slots, dim=-1)
    sim = torch.einsum("...kd,...jd->...kj", s, s)
    off_diag = 1.0 - torch.eye(K, device=slots.device, dtype=slots.dtype)
    return (sim * off_diag).sum(dim=(-1, -2)).mean() / (K * (K - 1))


def pool_attention_content(
    features: torch.Tensor,
    masks: torch.Tensor,
    valid: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Attention-weighted encoder features. features (B, T, N, D), masks (B, T, K, 1, H, W).

    valid (H, W) drops feature cells before the weights are renormalized.
    """
    b, t, k = masks.shape[:3]
    weights = masks.reshape(b, t, k, -1).float()
    if valid is not None:
        weights = weights * valid.reshape(-1).to(device=weights.device, dtype=weights.dtype)

    feats = features.float()
    assert weights.shape[-1] == feats.shape[-2], (
        f"attention locations {weights.shape[-1]} != feature tokens {feats.shape[-2]}"
    )
    return torch.einsum("btkn,btnd->btkd", weights, feats) / (
        weights.sum(dim=-1, keepdim=True) + eps
    )


def slot_spatial_descriptor(
    masks: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Soft spatial state from slot competition weights.

    masks: (B, T, K, 1, H, W), softmax over slots.
    Returns q (B, T, K, 6) = [cx, cy, log(tr+eps), a1, a2, log(m+eps)],
    mass (B, T, K), tr (B, T, K). Float32.
    """
    A = masks[..., 0, :, :].float().flatten(-2)
    H, W = masks.shape[-2:]
    y = (torch.arange(H, device=masks.device, dtype=torch.float32) + 0.5) / H * 2 - 1
    x = (torch.arange(W, device=masks.device, dtype=torch.float32) + 0.5) / W * 2 - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    x = xx.reshape(-1)
    y = yy.reshape(-1)
    w = A / (A.sum(dim=-1, keepdim=True) + eps)
    mass = A.mean(dim=-1)
    mean_x = (w * x).sum(-1)
    mean_y = (w * y).sum(-1)
    var_x = ((w * x.square()).sum(-1) - mean_x.square()).clamp_min(0)
    var_y = ((w * y.square()).sum(-1) - mean_y.square()).clamp_min(0)
    cov = (w * (x * y)).sum(-1) - mean_x * mean_y
    tr = var_x + var_y
    q = torch.stack(
        [mean_x, mean_y, torch.log(tr + eps), (var_x - var_y) / (tr + eps), (2 * cov) / (tr + eps), torch.log(mass + eps)],
        dim=-1,
    )
    return q, mass, tr


def attention_interior_mass(
    masks: torch.Tensor, valid: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fraction of each slot's attention inside valid, and where that mass is nonzero.

    masks: (B, T, K, 1, H, W). Returns frac (B, T, K) and keep (B, T, K) bool.
    """
    weights = masks.reshape(*masks.shape[:3], -1).float()
    v = valid.reshape(-1).to(device=weights.device, dtype=weights.dtype)
    total = weights.sum(dim=-1)
    interior = (weights * v).sum(dim=-1)
    return interior / total.clamp_min(eps), interior > 0


def _project_content(proj: nn.Module, content: torch.Tensor) -> torch.Tensor:
    b, t, k, d = content.shape
    z = proj(content.reshape(b * t * k, d)).reshape(b, t, k, -1)
    return F.normalize(z.float(), dim=-1)


def _unified_nce(
    z: torch.Tensor,
    temperature: float,
    keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Per-positive InfoNCE with the full different-index negative set.

    Anchor (b, t, k); negatives are every (b'', τ, j != k). Each positive
    (b', t', k) gets its own loss softplus(logsumexp_neg - s_pos / τ).
    Cross positives have b' != b, within positives b' == b and t' != t.
    L = (L_cross + L_within) / 2, each a uniform mean over its pairs.
    """
    b, t, k, _ = z.shape
    sim = torch.einsum("btkd,esjd->btkesj", z, z)
    neg = ~torch.eye(k, device=z.device, dtype=torch.bool).view(1, 1, k, 1, 1, k)
    if keep is not None:
        neg = neg & keep.view(1, 1, 1, b, t, k)
    neg_count = neg.sum(dim=(-3, -2, -1))
    q = (sim / temperature).masked_fill(~neg, -1e9).logsumexp(dim=(-3, -2, -1))
    pos_cos = sim.diagonal(dim1=2, dim2=5).permute(0, 1, 4, 2, 3)
    pair_loss = F.softplus(q[..., None, None] - pos_cos / temperature)

    same_b = torch.eye(b, device=z.device, dtype=torch.bool)
    same_t = torch.eye(t, device=z.device, dtype=torch.bool)
    cross = ~same_b[:, None, None, :, None]
    within = same_b[:, None, None, :, None] & ~same_t[None, :, None, None, :]
    anchor_ok = (neg_count > 0)[..., None, None]
    if keep is not None:
        anchor_ok = anchor_ok & keep[..., None, None] & keep.permute(2, 0, 1)[None, None]
    cross = (cross & anchor_ok).expand_as(pair_loss)
    within = (within & anchor_ok).expand_as(pair_loss)

    def _mean(values, mask):
        return values[mask].mean() if mask.any() else values.new_zeros(())

    loss_cross = _mean(pair_loss, cross)
    loss_within = _mean(pair_loss, within)
    loss = 0.5 * (loss_cross + loss_within)

    with torch.no_grad():
        hard = sim.masked_fill(~neg, float("-inf")).amax(dim=(-3, -2, -1))[..., None, None]
        margin = pos_cos.expand_as(pair_loss) - hard.expand_as(pair_loss)
        both = cross | within
        diag = {
            "contrast_margin": margin[both].mean() if both.any() else margin.new_zeros(()),
            "contrast_loss_cross": loss_cross.detach(),
            "contrast_loss_within": loss_within.detach(),
        }
    return loss, diag


def temporal_content_nce(
    proj: nn.Module,
    content: torch.Tensor,
    temperature: float = 1.0,
    keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Contrast attention-pooled encoder content, not slot latents.

    content: (B, T, K, D). z = normalize(proj(content)), computed in float32.
    One InfoNCE per same-index positive (other times and other sequences)
    against every different-index negative, with the cross-sequence and
    within-sequence means averaged so the scale matches one InfoNCE.
    keep (B, T, K) omits slot-times with an empty interior from the loss.
    """
    k = content.shape[2]
    assert k >= 2, f"temporal_content_nce requires at least 2 slots, got {k}"
    usable = content
    if keep is not None:
        dummy = torch.zeros_like(content)
        dummy[..., 0] = 1
        usable = torch.where(keep[..., None], content, dummy)
    z = _project_content(proj, usable)
    return _unified_nce(z, temperature, keep)


def effective_rank(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Entropy effective rank of an (N, D) matrix (Roy & Vetterli)."""
    x = x.detach().float()
    if x.size(0) < 2 or x.size(1) < 1:
        return x.new_zeros(())
    singular = torch.linalg.svdvals(x)
    p = singular / singular.sum().clamp_min(eps)
    p = p.clamp_min(eps)
    return torch.exp(-(p * p.log()).sum())


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def decode_rgb_reconstruction(
    decoder: nn.Module,
    slots: torch.Tensor,
    pixels: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Decode slots into per-slot RGB/masks, full reconstruction, and denorm target.

    slots: (B, T, K, D), pixels: (B, T, 3, H, W).
    Target is resized to the decoder's resolution if they differ.
    """
    B, T, K, D = slots.shape
    rgbs, masks = decoder(slots.reshape(B * T, K, D))
    recon = (rgbs * masks).sum(dim=1)
    h, w = recon.shape[-2:]
    mean = pixels.new_tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1)
    std = pixels.new_tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)
    target = (pixels * std + mean).clamp(0, 1).reshape(B * T, 3, *pixels.shape[-2:])
    if target.shape[-2:] != (h, w):
        target = F.interpolate(target, size=(h, w), mode="bilinear", align_corners=False)
    return {
        "recon": recon.reshape(B, T, 3, h, w),
        "target": target.reshape(B, T, 3, h, w),
        "rgbs": rgbs.reshape(B, T, K, 3, h, w),
        "masks": masks.reshape(B, T, K, 1, h, w),
    }


def rgb_reconstruction_loss(
    decoder: nn.Module,
    slots: torch.Tensor,
    pixels: torch.Tensor,
) -> torch.Tensor:
    """MSE between slot-decoded RGB and ImageNet-denormalized pixels."""
    out = decode_rgb_reconstruction(decoder, slots, pixels)
    return F.mse_loss(out["recon"], out["target"])


class GOLeWM(nn.Module):
    """Object-centric JEPA: slot encoder, OCVP slot predictor (`predictor`, used for planning)
    and a separate LeWM-style global predictor (`global_predictor` + `pred_proj`).

    `plan_with_global` switches planning onto that global embedding branch.
    """

    _OBSOLETE_KWARGS = {"mix_early_features", "inverse_head", "slot_action_head", "slot_projector"}
    _OBSOLETE_KEYS = (
        "spatial_head.",
        "contrastive_proj_early.",
        "inverse_head.",
        "slot_action_head.",
        "slot_projector.",
    )

    def __init__(
        self,
        encoder,
        predictor,
        global_predictor,
        action_encoder,
        slot_aggregator,
        projector,
        pred_proj,
        rgb_decoder=None,
        contrastive_proj=None,
        **obsolete,
    ):
        unknown = set(obsolete) - self._OBSOLETE_KWARGS
        if unknown:
            raise TypeError(f"GOLeWM() got unexpected keyword arguments: {', '.join(sorted(unknown))}")
        super().__init__()
        assert isinstance(projector.net[1], nn.BatchNorm1d), "GOLeWM needs a BatchNorm projector"
        self.encoder = encoder
        self.predictor = predictor
        self.global_predictor = global_predictor
        self.action_encoder = action_encoder
        self.slot_aggregator = slot_aggregator
        self.projector = projector
        self.pred_proj = pred_proj
        self.rgb_decoder = rgb_decoder
        self.contrastive_proj = contrastive_proj
        self.predict_slots = True
        self.plan_with_global = False
        self.cost_ignore_slot = None
        self._register_load_state_dict_pre_hook(self._upgrade_legacy_state_dict)

    def _upgrade_legacy_state_dict(self, state_dict, prefix, *_):
        """Drop keys of removed modules; map the old pre-aggregation head onto `contrastive_proj`."""
        own = self.state_dict()
        for key in [k for k in state_dict if k.startswith(prefix)]:
            name = key[len(prefix):]
            if name.startswith(self._OBSOLETE_KEYS):
                del state_dict[key]
            elif name.startswith("contrastive_proj."):
                if name not in own:
                    del state_dict[key]
                elif state_dict[key].shape != own[name].shape:
                    state_dict[key] = own[name].clone()
        for old, new in (("preg_agg_projector.local.0.", "contrastive_proj.net.0."),
                         ("preg_agg_projector.out.", "contrastive_proj.net.3.")):
            for key in [k for k in state_dict if k.startswith(prefix + old)]:
                target = new + key[len(prefix + old):]
                tensor = state_dict.pop(key)
                if own.get(target) is not None and own[target].shape == tensor.shape:
                    state_dict[prefix + target] = tensor

    def encode(self, info, return_content: bool = False):
        """Encode observations and actions into slots, global embedding and action embedding.
        info: dict with pixels and action keys
        """
        enc_out = self.encoder(info["pixels"].float(), return_content=return_content)
        if return_content:
            slots, info["slot_masks"], info["features"], info["content_features"] = enc_out
        else:
            slots, info["slot_masks"], info["features"] = enc_out
        info["slots"] = slots
        info["emb"], info["bn_stats"] = self.readout(slots)

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def readout(self, slots, stats=None):
        """Shared global readout G(S): aggregator -> projector, slots (B,T,K,D) -> (B,T,E).

        stats=None: normalize with the BN's own statistics (batch stats in train mode,
        updating the running ones; running stats in eval mode) and return them.
        stats given: normalize with them, never updating running stats.
        """
        b = slots.size(0)
        x = rearrange(self.slot_aggregator(slots), "b t d -> (b t) d")
        lin1, bn, act, lin2 = self.projector.net
        h = lin1(x).float()
        if stats is None:
            h_n = bn(h)
            stats = (h.mean(0), h.var(0, unbiased=False)) if bn.training else (bn.running_mean, bn.running_var)
            stats = tuple(v.detach() for v in stats)
        else:
            h_n = F.batch_norm(h, stats[0], stats[1], bn.weight, bn.bias, False, 0.0, bn.eps)
        return rearrange(lin2(act(h_n)), "(b t) d -> b t d", b=b), stats

    def predict(self, slots, act_emb):
        """OCVP slot prediction. slots: (B, T, K, D), act_emb: (B, T, A_emb)."""
        return self.predictor(slots, act_emb)

    def predict_global(self, emb, act_emb):
        preds = self.global_predictor(emb, act_emb)
        preds = self.pred_proj(rearrange(preds, "b t d -> (b t) d"))
        return rearrange(preds, "(b t) d -> b t d", b=emb.size(0))

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.
        pixels: (B, S, T, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon
        Rolls out slots with the OCVP predictor, or global embeddings if `plan_with_global`.
        """
        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        if self.plan_with_global:
            state = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
            predict = self.predict_global
        else:
            state = _init["slots"].unsqueeze(1).expand(B, S, -1, -1, -1)
            predict = self.predict
        state = rearrange(state, "b s ... -> (b s) ...").clone()
        act = rearrange(act_0, "b s ... -> (b s) ...")
        act_future = rearrange(act_future, "b s ... -> (b s) ...")

        HS = history_size
        for t in range(n_steps):
            pred = predict(state[:, -HS:], self.action_encoder(act)[:, -HS:])[:, -1:]
            state = torch.cat([state, pred], dim=1)
            act = torch.cat([act, act_future[:, t : t + 1]], dim=1)

        pred = predict(state[:, -HS:], self.action_encoder(act)[:, -HS:])[:, -1:]
        state = torch.cat([state, pred], dim=1)
        state = rearrange(state, "(b s) ... -> b s ...", b=B, s=S)
        info["predicted_emb" if self.plan_with_global else "predicted_slots"] = state
        return info

    def criterion(self, info_dict: dict):
        """Cost between the last predicted state and the goal, in slot or embedding space."""
        if self.plan_with_global:
            p, g = info_dict["predicted_emb"][..., -1:, :], info_dict["goal_emb"][..., -1:, :]
            reduce = torch.sum
        else:
            p = info_dict["predicted_slots"][..., -1:, :, :]
            g = info_dict["goal_slots"][..., -1:, :, :]
            drop = self.cost_ignore_slot
            if drop is not None:
                ignored = {int(drop)} if isinstance(drop, int) else {int(i) for i in drop}
                keep = [i for i in range(p.shape[-2]) if i not in ignored]
                index = torch.tensor(keep, device=p.device)
                p = p.index_select(-2, index)
                g = g.index_select(-2, index)
            reduce = torch.mean
        cost = F.mse_loss(p, g.expand_as(p).detach(), reduction="none")
        return reduce(cost, dim=tuple(range(2, p.ndim)))

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """Cost of action candidates given an info dict with goal and initial state."""
        assert "goal" in info_dict, "goal not in info_dict"
        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)
        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]
        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)
        goal.pop("action")
        goal = self.encode(goal)
        if self.plan_with_global:
            # encode drops the sample axis; put it back so the goal broadcasts over candidates
            info_dict["goal_emb"] = goal["emb"][:, None]
        else:
            info_dict["goal_slots"] = goal["slots"][:, None]
        return self.criterion(self.rollout(info_dict, action_candidates))
