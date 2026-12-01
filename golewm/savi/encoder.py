import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class CnnEncoder(nn.Module):
    def __init__(self, num_channels: List[int], kernel_sizes: List[int], strides: List[int], in_channels: int = 3
                 ) -> None:
        super().__init__()
        self.in_channels = in_channels
        if not (len(num_channels) == len(kernel_sizes) == len(strides)):
            raise ValueError(f"Expected num_channels, kernel_sizes, and strides to have the same length, but got "
                             f"{len(num_channels)}, {len(kernel_sizes)}, {len(strides)}.")

        layers = []
        for layer_num, (out_channels, kernel_size, stride) in enumerate(zip(num_channels, kernel_sizes, strides)):
            layers.append(SamePadConv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride))
            layers.append(nn.ReLU(inplace=False) if layer_num < len(num_channels) - 1 else nn.Identity())
            in_channels = out_channels
        self.encoder = nn.Sequential(*layers)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        batch_size, num_channels, height, width = images.size()
        if num_channels != self.in_channels:
            raise ValueError(f"Expected in_channels to be {self.in_channels}, but got {num_channels}.")
        embeddings = self.encoder(images)
        return embeddings


class SamePadConv2d(torch.nn.Conv2d):
    """Apply same padding so that out_size = in_size / stride."""
    @staticmethod
    def get_same_padding(size: int, kernel_size: int, stride: int, dilation: int) -> int:
        return max((math.ceil(size / stride) - 1) * stride + (kernel_size - 1) * dilation + 1 - size, 0)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        height, width = image.size()[-2:]
        height_padding = self.get_same_padding(height, self.kernel_size[0], self.stride[0], self.dilation[0])
        width_padding = self.get_same_padding(width, self.kernel_size[1], self.stride[1], self.dilation[1])

        if height_padding > 0 or width_padding > 0:
            image = F.pad(
                image, [width_padding // 2, width_padding - width_padding // 2, height_padding // 2, height_padding - height_padding // 2]
            )
        return F.conv2d(image, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class ImagePositionalEmbedding(nn.Module):
    """Soft image positional embedding as proposed by Slot Attention (https://arxiv.org/pdf/2006.15055, Section E.2)."""

    def __init__(self, feature_dim: int, image_size: Tuple[int, int] | int) -> None:
        """Initializes the positional embedding based on the image and feature dimensions.

        Args:
            feature_dim (int): Dimension of the image features the embedding is added to.
            image_size (Tuple[int, int]): Size of the input image.
        """
        super().__init__()
        self.projection = nn.Conv2d(4, feature_dim, kernel_size=1)
        if isinstance(image_size, int):
            image_size = (image_size, image_size)

        # Create a grid of shape (1, 4, H, W) with gradients  [0, 1] in [x, y, -x, -y] directions.
        y, x = [torch.linspace(-1.0, 1.0, steps=resolution) for resolution in image_size]
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        position = torch.stack([yy, xx], dim=-1)  # Shape: (H, W, 2).
        grid = torch.cat([position, 1.0 - position], dim=-1)
        self.register_buffer("grid", grid.unsqueeze(0).permute(0, 3, 1, 2))  # Shape: (1, 4, H, W).

    def forward(self, image_embeddings: torch.Tensor) -> torch.Tensor:
        batch_size, height, width, num_channels = image_embeddings.size()
        grid = self.grid.expand(batch_size, -1, -1, -1)
        projected_grid = self.projection(grid).permute(0, 2, 3, 1)  # Shape: (B, H, W, feature_dim)
        return image_embeddings + projected_grid


class SaviCnnEncoder(CnnEncoder):
    """CNN Encoder proposed by Slot Attention (https://arxiv.org/pdf/2006.15055, Section E.1)."""

    def __init__(
        self,
        image_size: int,
        num_channels: List[int],
        kernel_sizes: List[int],
        strides: List[int],
        content_layer: int | None = None,
        content_dim: int | None = None,
    ) -> None:
        super().__init__(num_channels, kernel_sizes, strides)
        self._feature_dim = num_channels[-1]
        # Conv block whose output (post-activation, pre-positional) is returned as `content`.
        if content_layer is None:
            content_layer = len(num_channels) - 1
        if not 0 <= content_layer < len(num_channels):
            raise ValueError(f"content_layer must be in [0, {len(num_channels) - 1}], got {content_layer}")
        self.content_layer = content_layer
        if content_dim is not None and content_dim != num_channels[content_layer]:
            raise ValueError(
                f"content_dim {content_dim} != num_channels[{content_layer}] ({num_channels[content_layer]})"
            )
        grid = image_size
        for stride in strides:
            grid = math.ceil(grid / stride)
        self._spatial_size = (grid, grid)
        self.positional_embedding = ImagePositionalEmbedding(
            feature_dim=num_channels[-1], image_size=(grid, grid)
        )
        self.register_buffer("contrast_valid", contrast_valid_mask(self, image_size), persistent=False)
        self._channels_last = False
        self._compiled_fwd = None

    def enable_speedups(self, channels_last: bool = True, compile: bool = True) -> "SaviCnnEncoder":
        """Opt-in speed-ups, numerically equivalent up to bf16 rounding; state_dict keys are unchanged.

        The compiled callable is a plain function attribute (not a submodule), so no `_orig_mod.` prefix
        appears in checkpoints.
        """
        if channels_last:
            self.to(memory_format=torch.channels_last)
            self._channels_last = True
        if compile:
            self._compiled_fwd = torch.compile(self._forward_impl)
        return self

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_compiled_fwd"] = None  # compiled callables are not picklable / deep-copyable
        return state

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    @property
    def spatial_size(self) -> Tuple[int, int]:
        return self._spatial_size

    def forward(self, images: torch.Tensor, return_content: bool = False):
        if self._channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        fn = self._compiled_fwd if self._compiled_fwd is not None else self._forward_impl
        return fn(images, return_content)

    def _forward_impl(self, images: torch.Tensor, return_content: bool = False):
        if return_content:
            split = 2 * self.content_layer + 2
            content = self.encoder[:split](images)
            embeddings = self.encoder[split:](content)
            if content.shape[-2:] != embeddings.shape[-2:]:
                content = F.adaptive_avg_pool2d(content, embeddings.shape[-2:])
            content = content.permute(0, 2, 3, 1).flatten(1, 2)
            embeddings = embeddings.permute(0, 2, 3, 1)
        else:
            embeddings = super().forward(images).permute(0, 2, 3, 1)  # Shape: (B, H, W, num_channels[-1]).
        tokens = self.positional_embedding(embeddings).flatten(1, 2)
        if return_content:
            return tokens, content
        return tokens


def _conv_support_valid(valid: torch.Tensor, conv: SamePadConv2d) -> torch.Tensor:
    """Feature cells whose window stays inside `valid`. Padding is invalid."""
    height, width = valid.shape
    k_h, k_w = conv.kernel_size
    s_h, s_w = conv.stride
    d_h, d_w = conv.dilation
    pad_h = SamePadConv2d.get_same_padding(height, k_h, s_h, d_h)
    pad_w = SamePadConv2d.get_same_padding(width, k_w, s_w, d_w)
    top, left = pad_h // 2, pad_w // 2
    x = F.pad(valid.float()[None, None], (left, pad_w - left, top, pad_h - top), value=0)
    windows = F.unfold(
        x, kernel_size=(k_h, k_w), dilation=(d_h, d_w), padding=0, stride=(s_h, s_w)
    )
    out_h = math.ceil(height / s_h)
    out_w = math.ceil(width / s_w)
    return windows.min(dim=1).values.view(out_h, out_w) > 0.5


def cnn_receptive_valid(encoder: SaviCnnEncoder, image_size: int) -> torch.Tensor:
    """True where the CNN receptive field does not touch zero padding. (H, W) bool."""
    valid = torch.ones(image_size, image_size, dtype=torch.bool)
    for module in encoder.encoder:
        if isinstance(module, SamePadConv2d):
            valid = _conv_support_valid(valid, module)
    return valid


def contrast_valid_mask(encoder: SaviCnnEncoder, image_size: int) -> torch.Tensor:
    """Receptive-field valid cells, eroded by one feature cell."""
    valid = cnn_receptive_valid(encoder, image_size)
    invalid = (~valid).float()[None, None]
    dilated = F.max_pool2d(invalid, kernel_size=3, stride=1, padding=1)[0, 0] > 0
    return ~dilated


class SaviCnnDecoder(CnnEncoder):
    """CNN Decoder proposed by Slot Attention (https://arxiv.org/pdf/2006.15055, Section E.3)."""

    def __init__(
        self,
        image_size: Tuple[int, int],
        num_channels: List[int],
        kernel_sizes: List[int],
        strides: List[int],
        in_channels: int,
    ) -> None:
        num_channels, kernel_sizes, strides = list(num_channels), list(kernel_sizes), list(strides)
        super().__init__(num_channels + [4], kernel_sizes + [3], strides + [1], in_channels)
        self.image_size = tuple(image_size)
        self.slot_dim = in_channels
        self.positional_embedding = ImagePositionalEmbedding(feature_dim=in_channels, image_size=self.image_size)

    def forward(self, slots: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_slots, slot_dim = slots.size()
        if slot_dim != self.slot_dim:
            raise ValueError(f"Expected slot dimension to be {self.slot_dim}, but got {slot_dim}")

        slots = slots.reshape(-1, 1, 1, slot_dim).expand(-1, *self.image_size, -1)
        slots = self.positional_embedding(slots)
        slots = slots.permute(0, 3, 1, 2)
        decoded = super().forward(slots).reshape(batch_size, -1, 4, *self.image_size)
        rgbs, mask_logits = decoded.split([3, 1], dim=2)
        masks = F.softmax(mask_logits, dim=1)
        return rgbs, masks
