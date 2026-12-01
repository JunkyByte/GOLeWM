import torch
import torch.nn as nn


class Corrector(nn.Module):
    def __init__(
        self,
        num_slots: int,
        slot_dim: int,
        feature_dim: int,
        num_iterations: int,
        num_iterations_recurrent: int | None = None,
        input_feature_dim: int | None = None,
        hidden_dim: int = 128,
        epsilon: float = 1e-8,
        temperature: float = 1.0,
        **obsolete,
    ) -> None:
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.feature_dim = feature_dim
        self.input_feature_dim = input_feature_dim or feature_dim
        self.num_iterations = num_iterations
        self.num_iterations_recurrent = (
            num_iterations if num_iterations_recurrent is None else num_iterations_recurrent
        )
        self.hidden_dim = hidden_dim
        self.epsilon = epsilon
        self.temperature = temperature
        self.scale = slot_dim ** -0.5

        self.feature_proj = nn.Sequential(
            nn.LayerNorm(self.input_feature_dim, eps=0.001),
            nn.Linear(self.input_feature_dim, feature_dim),
        )

        # Normalization layers.
        self.norm_input = nn.LayerNorm(feature_dim, eps=0.001)
        self.norm_slot = nn.LayerNorm(slot_dim, eps=0.001)
        self.norm_mlp = nn.LayerNorm(slot_dim, eps=0.001)

        # Embedding layers.
        self.to_q = nn.Linear(slot_dim, slot_dim)
        self.to_k = nn.Linear(feature_dim, slot_dim)
        self.to_v = nn.Linear(feature_dim, slot_dim)

        # Slot update functions.
        self.gru = nn.GRUCell(slot_dim, slot_dim)
        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, slot_dim),
        )

    def forward(
        self,
        image_features: torch.Tensor,
        slots: torch.Tensor,
        is_first: bool = True,
    ) -> torch.Tensor:
        """Apply slot attention on image features.

        Args:
            image_features (torch.Tensor): Image feature vectors extracted by the encoder.
            slots (torch.Tensor): Predicted slots from the predictor or initializer.
            is_first: If True use num_iterations (t=0); else num_iterations_recurrent.

        Returns:
            torch.Tensor: Slot representation after applying the attention mechanism.
        """
        self.attention_masks = None
        n_iters = self.num_iterations if is_first else self.num_iterations_recurrent

        image_features = self.feature_proj(image_features)
        image_features = self.norm_input(image_features)
        k, v = self.to_k(image_features), self.to_v(image_features)  # (batch_size, num_locs, slot_dim)

        # Iterative refinement of the slot representations.
        for step in range(n_iters):
            slots_prev = slots
            slots = self.norm_slot(slots)
            q = self.to_q(slots)  # (batch_size, num_slots, slot_dim)

            dots = self.attention_logits(q, k)
            competition = dots.softmax(dim=1) + self.epsilon  # per-location slot assignment, sums to 1 over slots
            attn = competition / competition.sum(dim=-1, keepdim=True)  # per-slot spatial weights for the GRU update
            self.attention_masks = competition
            updates = torch.einsum('b i d , b d j -> b i j', attn, v)  # (batch_size, num_slots, slot_dim)
            slots = self.update(slots_prev, updates)
        return slots

    def update(self, slots_prev: torch.Tensor, updates: torch.Tensor) -> torch.Tensor:
        """GRU + MLP slot update from pooled values (B, K, D)."""
        batch_size, num_slots, dim = updates.shape
        slots = self.gru(updates.reshape(-1, dim), slots_prev.reshape(-1, dim))
        slots = slots.reshape(batch_size, num_slots, dim)
        return slots + self.mlp(self.norm_mlp(slots))

    def attention_logits(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Pre-softmax slot-vs-location logits (B, K, N)."""
        return torch.einsum('b i d , b j d -> b i j', q, k) * self.scale / self.temperature

    def get_attention_masks(self):
        """Per-location slot competition weights (softmax over slots, sum to 1 per pixel)."""
        return self.attention_masks
