import math

import torch
import torch.nn as nn

from golewm.savi.corrector import Corrector
from golewm.savi.dynamics import TransformerPredictor
from golewm.savi.initializer import SlotInitializer


_SLOT_INIT_PARAMS = {"initial_slots", "slots_mu", "slots_sigma"}


@torch.no_grad()
def init_xavier_(model: nn.Module):
    for name, tensor in model.named_parameters():
        if name.rsplit(".", 1)[-1] in _SLOT_INIT_PARAMS:
            continue
        if name.endswith(".bias"):
            tensor.zero_()
        elif len(tensor.shape) <= 1:
            pass
        else:
            torch.nn.init.xavier_uniform_(tensor)


@torch.no_grad()
def init_slot_attention_(corrector, initializer):
    """Xavier the corrector, then restore GRU and slot-init parameters."""
    init_xavier_(corrector)
    init_xavier_(initializer)
    torch.nn.init.zeros_(corrector.gru.bias_ih)
    torch.nn.init.zeros_(corrector.gru.bias_hh)
    torch.nn.init.orthogonal_(corrector.gru.weight_hh)
    limit = math.sqrt(6.0 / (1 + initializer.slot_dim))
    if hasattr(initializer, "slots_mu"):
        torch.nn.init.uniform_(initializer.slots_mu, -limit, limit)
        torch.nn.init.uniform_(initializer.slots_sigma, -limit, limit)
    if hasattr(initializer, "initial_slots"):
        torch.nn.init.uniform_(initializer.initial_slots, -limit, limit)


class SlotEncoder(nn.Module):
    def __init__(
        self,
        corrector: Corrector,
        spatial_encoder: nn.Module,
        initializer: SlotInitializer,
        temporal_recurrence: bool = False,
        dynamics: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.corrector = corrector
        self.spatial_encoder = spatial_encoder
        self.initializer = initializer
        self.temporal_recurrence = temporal_recurrence
        if temporal_recurrence and dynamics is None:
            dynamics = TransformerPredictor(slot_dim=corrector.slot_dim)
        self.dynamics = dynamics
        self._initialize_parameters()

    @torch.no_grad()
    def _initialize_parameters(self):
        for module in self.children():
            if module is self.corrector or module is self.initializer:
                continue
            init_xavier_(module)
        init_slot_attention_(self.corrector, self.initializer)

    @property
    def num_slots(self) -> int:
        return self.corrector.num_slots

    @property
    def slot_dim(self) -> int:
        return self.corrector.slot_dim

    def encode_frame(
        self,
        image: torch.Tensor,
        prev_slots: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        return_content: bool = False,
    ):
        batch_size = image.size(0)
        if prev_slots is None:
            slots = self.initializer(batch_size)
        else:
            assert self.dynamics is not None
            slots = self.dynamics(prev_slots, actions)
        if return_content:
            features, content = self.spatial_encoder(image, return_content=True)
        else:
            features = self.spatial_encoder(image)
            content = None
        slots = self.corrector(features, slots, is_first=prev_slots is None)
        h, w = self.spatial_encoder.spatial_size
        mask = self.corrector.get_attention_masks().view(batch_size, self.num_slots, 1, h, w)
        if return_content:
            return slots, mask, features, content
        return slots, mask, features

    def forward(
        self,
        images: torch.Tensor,
        actions: torch.Tensor | None = None,
        return_content: bool = False,
    ):
        batch_size, sequence_length = images.shape[:2]
        if not self.temporal_recurrence:
            flat = images.reshape(batch_size * sequence_length, *images.shape[2:])
            encoded = self.encode_frame(flat, return_content=return_content)
            if return_content:
                slots, mask, features, content = encoded
                content = content.reshape(batch_size, sequence_length, *content.shape[1:])
            else:
                slots, mask, features = encoded
                content = None
            slots = slots.view(batch_size, sequence_length, self.num_slots, self.slot_dim)
            slot_masks = mask.view(batch_size, sequence_length, *mask.shape[1:])
            features = features.reshape(batch_size, sequence_length, *features.shape[1:])
            if return_content:
                return slots, slot_masks, features, content
            return slots, slot_masks, features

        slots_list, masks_list, features_list, content_list = [], [], [], []
        prev_slots = None
        action_cond = (
            self.dynamics is not None
            and getattr(self.dynamics, "action_embedding", None) is not None
        )
        for t in range(sequence_length):
            # action[t-1] transitions slots[t-1] -> prior for frame t
            act_t = actions[:, t - 1] if action_cond and actions is not None and t > 0 else None
            encoded = self.encode_frame(
                images[:, t],
                prev_slots=prev_slots,
                actions=act_t,
                return_content=return_content,
            )
            if return_content:
                slots, mask, features, content = encoded
                content_list.append(content)
            else:
                slots, mask, features = encoded
            slots_list.append(slots)
            masks_list.append(mask)
            features_list.append(features)
            prev_slots = slots
        slots = torch.stack(slots_list, dim=1).reshape(
            batch_size, sequence_length, self.num_slots, self.slot_dim
        )
        slot_masks = torch.stack(masks_list, dim=1)
        features = torch.stack(features_list, dim=1)
        if return_content:
            return slots, slot_masks, features, torch.stack(content_list, dim=1)
        return slots, slot_masks, features
