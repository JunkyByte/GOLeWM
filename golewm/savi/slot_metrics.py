import math
import torch
import torch.nn.functional as F

from golewm.savi.visualizations import slot_masks_per_pixel


def soft_iou(m1: torch.Tensor, m2: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft IoU over spatial dims. m1, m2: (..., H, W) -> (...)."""
    intersection = torch.minimum(m1, m2).sum(dim=(-1, -2))
    union = torch.maximum(m1, m2).sum(dim=(-1, -2))
    return intersection / (union + eps)


@torch.no_grad()
def compute_slot_stats(slots: torch.Tensor, slot_masks: torch.Tensor) -> dict[str, torch.Tensor]:
    """Scalar diagnostics for slot attention and slot vectors."""
    m_pixel = slot_masks_per_pixel(slot_masks).squeeze(-3)  # (B, T, S, H, W)
    num_slots = m_pixel.shape[2]

    slots_flat = slots.reshape(-1, slots.shape[2], slots.shape[3])
    stats = {"slot_norm": slots_flat.norm(dim=-1).mean().detach()}
    stats.update(compute_mask_iou_stats(m_pixel))
    stats.update(compute_temporal_cos_gap(slots))

    if num_slots < 2:
        # Per-pixel masks renormalize to exactly 1 for a lone slot (no competition to
        # measure), and pairwise/usage-spread stats need at least 2 slots to compare.
        return stats

    m_flat = m_pixel.clamp(min=1e-8).reshape(*m_pixel.shape[:3], -1)
    entropy = -(m_flat * m_flat.log()).sum(dim=2).mean()

    peak = m_pixel.max(dim=2).values.mean()
    winner_frac = (m_pixel.max(dim=2).values > 0.5).float().mean()

    usage = m_pixel.sum(dim=(-2, -1)).mean(dim=(0, 1))  # (S,)
    usage = usage / usage.sum().clamp(min=1e-8)

    # Per-index mass (fraction of the frame) and its spread across samples. An object-bound
    # slot keeps a near-constant mass; a slot doing a spatial split changes mass with the scene.
    frame_mass = m_pixel.mean(dim=(-2, -1)).reshape(-1, num_slots).float()  # (B*T, S)
    mass_mean = frame_mass.mean(dim=0)
    mass_std = frame_mass.std(dim=0, unbiased=False)
    for k in range(num_slots):
        stats[f"slot_mass_k{k}"] = mass_mean[k]
        stats[f"slot_mass_std_k{k}"] = mass_std[k]
    stats["slot_mass_std"] = mass_std.mean()
    # Saturation of the softmax: (slot, pixel) weights below 1e-6 (masks carry +eps)
    # and (frame, slot) pairs whose slot owns no pixel at all.
    raw = slot_masks.float()
    stats["slot_mask_zero_frac"] = (raw < 1e-6).float().mean()
    stats["slot_dead_frac"] = (raw.flatten(3).amax(dim=-1) < 1e-6).float().mean()

    slots_norm = F.normalize(slots_flat, dim=-1)
    cos = torch.bmm(slots_norm, slots_norm.transpose(1, 2))
    offdiag = ~torch.eye(num_slots, dtype=torch.bool, device=cos.device)
    pairwise_cos = cos[:, offdiag].mean()

    stats.update(
        {
            "slot_mask_entropy": entropy.detach(),
            "slot_mask_entropy_norm": (entropy / math.log(num_slots)).detach(),  # H(A)/log K, comparable across K
            "slot_mask_peak": peak.detach(),
            "slot_mask_winner_frac": winner_frac.detach(),
            "slot_usage_std": usage.std().detach(),
            "slot_usage_min": usage.min().detach(),
            "slot_usage_max": usage.max().detach(),
            "slot_pairwise_cos": pairwise_cos.detach(),
        }
    )
    return stats


@torch.no_grad()
def compute_mask_iou_stats(m_pixel: torch.Tensor, eps: float = 1e-6) -> dict[str, torch.Tensor]:
    """Pairwise and temporal identity soft-IoU. m_pixel: (B, T, K, H, W)."""
    B, T, K, H, W = m_pixel.shape
    temporal = soft_iou(m_pixel[:, :-1], m_pixel[:, 1:])  # (B, T-1, K)
    stats = {"slot_temporal_mask_iou": temporal.mean().detach()}
    if K < 2:
        # No pairwise comparison possible with a single slot.
        return stats
    m = m_pixel.reshape(B * T, K, H, W)
    inter = torch.minimum(m[:, :, None], m[:, None, :]).sum(dim=(-2, -1))
    union = torch.maximum(m[:, :, None], m[:, None, :]).sum(dim=(-2, -1))
    iou = inter / (union + eps)
    off = ~torch.eye(K, dtype=torch.bool, device=iou.device)
    pairwise = iou[:, off].reshape(B * T, -1)
    stats["slot_mask_pairwise_iou_max"] = pairwise.amax(dim=-1).mean().detach()
    return stats


@torch.no_grad()
def compute_temporal_cos_gap(slots: torch.Tensor) -> dict[str, torch.Tensor]:
    """pos − neg adjacent-timestep cosine with identity matching. slots: (B, T, K, D)."""
    K = slots.size(2)
    a = F.normalize(slots[:, :-1], dim=-1)
    b = F.normalize(slots[:, 1:], dim=-1)
    sim = torch.einsum("btid,btjd->btij", a, b)
    pos = sim.diagonal(dim1=-2, dim2=-1).mean()
    if K < 2:
        # No other slot to use as a negative; report the raw temporal self-similarity.
        return {"slot_temporal_cos_gap": pos.detach()}
    off = 1.0 - torch.eye(K, device=slots.device, dtype=slots.dtype)
    neg = (sim * off).sum(dim=(-1, -2)).mean() / (K * (K - 1))
    return {"slot_temporal_cos_gap": (pos - neg).detach()}


@torch.no_grad()
def compute_slot_vector_stats(slots: torch.Tensor) -> dict[str, torch.Tensor]:
    """Mask-free slot population diagnostics. slots: (B, T, K, D)."""
    from golewm.model import effective_rank, slot_pairwise_cos

    slots_f = slots.float()
    norms = slots_f.norm(dim=-1)
    stats = {
        "slot_norm_mean": norms.mean(),
        "slot_norm_std": norms.std(unbiased=False),
        "slot_pairwise_cos": slot_pairwise_cos(slots),
        "slot_effective_rank": effective_rank(slots_f.reshape(-1, slots_f.size(-1))),
    }
    return {k: v.detach() for k, v in stats.items()}
