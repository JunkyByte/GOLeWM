import colorsys
import math
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import rgb_to_grayscale
from typing import List, Optional


def slot_color(slot_index: int, num_slots: int, saturation: float = 1.0, lightness: float = 0.5) -> torch.Tensor:
    num_slots = max(num_slots, 2)
    hue = (slot_index / (num_slots - 1)) * (1 - (1 / num_slots))
    return torch.Tensor(colorsys.hls_to_rgb(hue, lightness, saturation))


def make_grid(images: torch.Tensor, num_columns: int, padding: int = 2, pad_color: Optional[torch.Tensor] = None) -> torch.Tensor:
    if not torch.is_tensor(images):
        raise TypeError(f"Expected images as type tensor, got {type(images)}")

    if pad_color is None:
        pad_color = torch.Tensor([0., 0., 0.])
    if pad_color.numel() != 3:
        raise ValueError("pad_color must have exactly 3 elements (RGB)")

    if images.ndim != 4:
        raise ValueError("Expected images of shape (num_images, num_channels, height, width)")
    num_images, num_channels, height, width = images.size()
    if num_channels != 3:
        raise ValueError("Expected images with 3 channels (RGB)")

    # Create background grid with pad_color.
    num_columns = min(num_columns, num_images)
    num_rows = int(math.ceil(float(num_images) / num_columns))
    height, width = int(height + padding), int(width + padding)
    grid = pad_color.unsqueeze(1).unsqueeze(2).repeat(1, height * num_rows + padding, width * num_columns + padding).to(images.device, images.dtype)

    # Copy each image into its corresponding position in the grid.
    image_index = 0
    for row in range(num_rows):
        for col in range(num_columns):
            if image_index >= num_images:
                break
            grid.narrow(1, row * height + padding, height - padding).narrow(2, col * width + padding, width - padding).copy_(images[image_index])
            image_index += 1
    return grid


def make_row(images: torch.Tensor, max_sequence_length: Optional[int] = None, padding: int = 2, pad_color: Optional[torch.Tensor] = None) -> torch.Tensor:
    sequence_length, _, _, _ = images.size()
    n_cols = min(sequence_length, max_sequence_length) if max_sequence_length is not None else sequence_length
    return make_grid(images[:n_cols], num_columns=n_cols, padding=padding, pad_color=pad_color)


def stack_rows(rows: List[torch.Tensor], height_spacing: int = 2) -> torch.Tensor:
    grid = []
    for row_index, row in enumerate(rows):
        grid.append(row.cpu())
        if row_index < len(rows) - 1:
            grid.append(torch.ones(3, height_spacing, row.size(2)))
    return torch.cat(grid, dim=1)


def slot_masks_per_pixel(masks: torch.Tensor) -> torch.Tensor:
    """Per-pixel slot weights summing to 1 over the slot dimension."""
    has_channel = masks.shape[-3] == 1
    m = masks.squeeze(-3) if has_channel else masks
    m = m / m.sum(dim=-3, keepdim=True).clamp(min=1e-8)
    return m.unsqueeze(-3) if has_channel else m


def create_segmentation_overlay(images: torch.Tensor, masks: torch.Tensor, background_brightness: float = 0.4) -> torch.Tensor:
    sequence_length, num_slots, _, width, height = masks.size()
    device, dtype = images.device, images.dtype
    segmentations = background_brightness * rgb_to_grayscale(images, num_output_channels=3)
    for slot_index in range(num_slots):
        color = slot_color(slot_index, num_slots).to(device=device, dtype=dtype)
        segmentations[:] += (1 - background_brightness) * masks[:, slot_index].repeat(1, 3, 1, 1) * color.unsqueeze(0).unsqueeze(2).unsqueeze(3).repeat(sequence_length, 1, width, height)
    return segmentations


def upsample_masks(masks, size: int) -> torch.Tensor:
    """(T, S, h, w) numpy or tensor -> (T, S, size, size), still summing to 1 over S."""
    t = torch.as_tensor(masks, dtype=torch.float32)
    up = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False).clamp(min=0)
    return up / up.sum(dim=1, keepdim=True).clamp(min=1e-8)


def resize_slot_tensor(x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    """Resize a (T, num_slots, C, H, W) slot tensor to (T, num_slots, C, out_h, out_w)."""
    T, num_slots, C, H, W = x.shape
    if (H, W) == (out_h, out_w):
        return x
    x = F.interpolate(x.reshape(T * num_slots, C, H, W), size=(out_h, out_w), mode="bilinear", align_corners=False)
    return x.view(T, num_slots, C, out_h, out_w)


@torch.no_grad()
def visualize_rgb_decoder(
    target: torch.Tensor,
    recon: torch.Tensor,
    rgbs: torch.Tensor,
    masks: torch.Tensor,
) -> torch.Tensor:
    """Build a grid: GT frames, full reconstruction, and one row per slot's masked RGB.

    target, recon: (T, 3, H, W) in [0, 1]. rgbs: (T, K, 3, H, W). masks: (T, K, 1, H, W).
    """
    target, recon, rgbs, masks = target.cpu(), recon.cpu(), rgbs.cpu(), masks.cpu()
    num_slots = rgbs.size(1)
    rows = [make_row(target), make_row(recon)]
    per_slot = rgbs * masks
    for i in range(num_slots):
        rows.append(make_row(per_slot[:, i], pad_color=slot_color(i, num_slots)))
    return stack_rows(rows)


@torch.no_grad()
def visualize_slot_attention(
    pixels: torch.Tensor,
    slot_masks: torch.Tensor,
    mean,
    std,
) -> torch.Tensor:
    """Build a grid: input frames, combined overlay, and one row per slot."""
    mean = torch.as_tensor(mean, device=pixels.device, dtype=pixels.dtype).view(3, 1, 1)
    std = torch.as_tensor(std, device=pixels.device, dtype=pixels.dtype).view(3, 1, 1)
    pixels = (pixels * std + mean).clamp(0, 1).cpu()
    _, _, h, w = pixels.shape
    masks = slot_masks_per_pixel(resize_slot_tensor(slot_masks.cpu(), h, w))
    num_slots = masks.shape[1]
    rows = [
        make_row(pixels),
        make_row(create_segmentation_overlay(pixels, masks)),
    ]
    for i in range(num_slots):
        single = torch.zeros_like(masks)
        single[:, i] = masks[:, i]
        rows.append(make_row(create_segmentation_overlay(pixels, single)))
    return stack_rows(rows)
