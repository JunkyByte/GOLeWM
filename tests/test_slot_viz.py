"""Checks for the slot visualization and slot metric helpers."""

import math

import torch


from golewm.savi.slot_metrics import compute_slot_stats
from golewm.savi.visualizations import slot_masks_per_pixel, visualize_slot_attention

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def make_checkerboard(h: int, w: int, tile: int = 16) -> torch.Tensor:
    """RGB checkerboard in [0, 1], shape (3, H, W)."""
    yy, xx = torch.meshgrid(
        torch.arange(h), torch.arange(w), indexing="ij"
    )
    board = ((yy // tile + xx // tile) % 2).float()
    rgb = torch.stack([board, 1 - board, 0.5 * torch.ones(h, w)], dim=0)
    return rgb


def make_center_slot_masks(
    h: int,
    w: int,
    num_slots: int,
    center_slot_frac: float,
    square_ratio: float = 0.25,
) -> torch.Tensor:
    """Per-pixel slot weights summing to 1; slot 0 peaks in center square."""
    uniform = 1.0 / num_slots
    masks = torch.full((1, num_slots, 1, h, w), uniform)
    ch, cw = max(1, int(h * square_ratio)), max(1, int(w * square_ratio))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    rest = (1.0 - center_slot_frac) / (num_slots - 1)
    for s in range(num_slots):
        val = center_slot_frac if s == 0 else rest
        masks[0, s, 0, y0 : y0 + ch, x0 : x0 + cw] = val
    return masks


def make_corrector_style_masks(
    h: int,
    w: int,
    num_slots: int,
    center_slot_frac: float,
    square_ratio: float = 0.25,
) -> torch.Tensor:
    """Legacy corrector storage: competition softmax then spatial norm per slot."""
    comp = make_center_slot_masks(h, w, num_slots, center_slot_frac, square_ratio)[0, :, 0]
    raw = comp / comp.sum(dim=(-2, -1), keepdim=True)
    return raw.unsqueeze(0).unsqueeze(2)


def center_pixel_peak(masks: torch.Tensor) -> float:
    m = masks[0, :, 0]  # (S, H, W)
    m_pixel = m / m.sum(dim=0, keepdim=True)
    h, w = m.shape[-2:]
    return float(m_pixel[:, h // 2, w // 2].max())


def test_uniform_masks_metrics():
    h, w, s = 64, 64, 4
    masks = torch.ones(1, 1, s, 1, h, w) / s
    slots = torch.randn(1, 1, s, 16)
    stats = compute_slot_stats(slots, masks)
    assert abs(stats["slot_mask_peak"].item() - 0.25) < 1e-4
    assert abs(stats["slot_mask_entropy"].item() - math.log(s)) < 1e-4


def test_center_fraction_peak_and_viz_shape():
    h, w, s = 128, 128, 4
    for frac in (0.25, 0.5, 1.0):
        masks = make_center_slot_masks(h, w, s, frac)
        assert abs(center_pixel_peak(masks) - frac) < 1e-5

        rgb = make_checkerboard(h, w)
        mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
        pixels = ((rgb - mean) / std).unsqueeze(0)
        grid = visualize_slot_attention(pixels, masks, IMAGENET_MEAN, IMAGENET_STD)
        assert grid.ndim == 3 and grid.shape[0] == 3
        assert grid.shape[1] > h * (2 + s)


def test_winner_frac_increases_with_center_dominance():
    h, w, s = 64, 64, 4
    slots = torch.randn(1, 1, s, 16)
    square = 0.25
    ch = int(h * square)
    n_center = ch * ch
    n_total = h * w

    low = make_center_slot_masks(h, w, s, 0.30, square_ratio=square)
    high = make_center_slot_masks(h, w, s, 1.0, square_ratio=square)

    w_low = compute_slot_stats(slots, low.unsqueeze(0))["slot_mask_winner_frac"].item()
    w_high = compute_slot_stats(slots, high.unsqueeze(0))["slot_mask_winner_frac"].item()

    assert w_low == 0.0
    assert abs(w_high - n_center / n_total) < 0.02


def test_corrector_style_masks_are_tiny_but_viz_has_color():
    h, w, s = 128, 128, 4
    raw = make_corrector_style_masks(h, w, s, 0.53)
    assert raw.max() < 0.01

    m_pixel = slot_masks_per_pixel(raw)
    assert m_pixel[0, 0, 0, h // 2, w // 2].item() > 0.4

    rgb = make_checkerboard(h, w)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    pixels = ((rgb - mean) / std).unsqueeze(0)
    grid = visualize_slot_attention(pixels, raw, IMAGENET_MEAN, IMAGENET_STD)
    overlay = grid[:, 130:260]
    assert overlay.std() > 0.05


def test_corrector_exports_competition_masks():
    from golewm.savi.corrector import Corrector

    corrector = Corrector(num_slots=4, slot_dim=8, feature_dim=8, num_iterations=2)
    features = torch.randn(2, 64, 8)
    slots = torch.randn(2, 4, 8)
    corrector(features, slots)
    masks = corrector.get_attention_masks()
    assert masks.shape == (2, 4, 64)
    assert torch.allclose(masks.sum(dim=1), torch.ones(2, 64), atol=1e-5)


def test_competition_masks_viz_without_extra_norm():
    h, w, s = 128, 128, 4
    masks = make_center_slot_masks(h, w, s, 0.6)
    assert masks.max() > 0.1

    rgb = make_checkerboard(h, w)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    pixels = ((rgb - mean) / std).unsqueeze(0)
    grid = visualize_slot_attention(pixels, masks, IMAGENET_MEAN, IMAGENET_STD)
    assert grid[:, 130:260].std() > 0.05
