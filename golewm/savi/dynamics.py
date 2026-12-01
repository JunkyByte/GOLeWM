import torch
import torch.nn as nn

from golewm.savi.positional_encoding import SinusoidalPositionalEncoding


@torch.no_grad()
def init_xavier_(model: nn.Module):
    for name, tensor in model.named_parameters():
        if name.endswith(".bias"):
            tensor.zero_()
        elif len(tensor.shape) <= 1:
            pass
        else:
            torch.nn.init.xavier_uniform_(tensor)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, emb_dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        assert emb_dim % num_heads == 0
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.q = nn.Linear(emb_dim, emb_dim, bias=False)
        self.k = nn.Linear(emb_dim, emb_dim, bias=False)
        self.v = nn.Linear(emb_dim, emb_dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.out_projection = nn.Linear(emb_dim, emb_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        dim_head = D // self.num_heads
        q = self.q(x).view(B, N, self.num_heads, dim_head).transpose(1, 2)
        k = self.k(x).view(B, N, self.num_heads, dim_head).transpose(1, 2)
        v = self.v(x).view(B, N, self.num_heads, dim_head).transpose(1, 2)
        # (B, heads, N, dim_head) -> (B * heads, N, dim_head)
        q = q.reshape(B * self.num_heads, N, dim_head)
        k = k.reshape(B * self.num_heads, N, dim_head)
        v = v.reshape(B * self.num_heads, N, dim_head)
        scale = dim_head**-0.5
        attn = (torch.einsum("b i d, b j d -> b i j", q, k) * scale).softmax(dim=-1)
        attn = self.drop(attn)
        out = torch.einsum("b i j, b j d -> b i d", attn, v)
        out = out.reshape(B, self.num_heads, N, dim_head).transpose(1, 2)
        out = out.reshape(B, N, D)
        return self.out_projection(out)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_size: int, pre_norm: bool = False):
        super().__init__()
        self.pre_norm = pre_norm
        self.attn = MultiHeadSelfAttention(emb_dim=embed_dim, num_heads=num_heads)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_size),
            nn.ReLU(),
            nn.Linear(mlp_size, embed_dim),
        )
        self.layernorm_query = nn.LayerNorm(embed_dim, eps=1e-6)
        self.layernorm_mlp = nn.LayerNorm(embed_dim, eps=1e-6)
        init_xavier_(self)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.pre_norm:
            x = inputs + self.attn(self.layernorm_query(inputs))
            return x + self.mlp(self.layernorm_mlp(x))
        x = self.layernorm_query(inputs + self.attn(inputs))
        return self.layernorm_mlp(x + self.mlp(x))


class TransformerPredictor(nn.Module):
    """SAVi-style slot dynamics: (B, K, D) -> next-step slot prior (B, K, D)."""

    def __init__(
        self,
        slot_dim: int,
        num_heads: int = 4,
        mlp_size: int = 256,
        action_dim: int | None = None,
    ):
        super().__init__()
        self.slot_dim = slot_dim
        self.transformer = TransformerBlock(slot_dim, num_heads, mlp_size)
        self.action_embedding = (
            nn.Linear(action_dim, slot_dim) if action_dim is not None else None
        )

    def forward(
        self, slots: torch.Tensor, actions: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.action_embedding is not None:
            assert actions is not None, "actions required for action-conditional predictor"
            tokens = torch.cat(
                (slots, self.action_embedding(actions).unsqueeze(1)), dim=1
            )
            return self.transformer(tokens)[:, :-1]
        return self.transformer(slots)


def _causal_mask(seq_len: int, device, dtype) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    return torch.triu(mask, diagonal=1)


# Additive attention masks. A float src_mask is added to the logits before softmax.
SPATIAL_MODES = ("full", "self", "action")
TEMPORAL_MODES = ("full", "self")


def _self_mask(seq_len: int, device, dtype) -> torch.Tensor:
    """Each token attends only to itself."""
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    mask.fill_diagonal_(0)
    return mask


def _slot_action_mask(seq_len: int, device, dtype) -> torch.Tensor:
    """Slot-slot logits are -inf. Slots may still attend to the last token.

    The last token is the action token. It attends only to itself, so it cannot
    carry information from one slot to another.
    """
    mask = _self_mask(seq_len, device, dtype)
    if seq_len > 1:
        mask[:-1, -1] = 0
    return mask


class OCVPSeqDynamicsModel(nn.Module):
    def __init__(
        self,
        num_slots: int,
        slot_dim: int,
        act_emb_dim: int,
        token_dim: int = 1024,
        mlp_dim: int = 2048,
        num_layers: int = 4,
        num_heads: int = 16,
        residual: bool = True,
        input_buffer_size: int = 5,
        dropout: float = 0.1,
        emb_dropout: float = 0.0,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.input_buffer_size = input_buffer_size
        self.residual = residual

        self.mlp_in = nn.Linear(slot_dim, token_dim)
        self.mlp_out = nn.Linear(token_dim, slot_dim)
        # With residual=True the predictor starts as an exact copy of the last slots.
        nn.init.zeros_(self.mlp_out.weight)
        nn.init.zeros_(self.mlp_out.bias)
        self.act_proj = nn.Linear(act_emb_dim, token_dim)

        self.transformer_encoders = nn.Sequential(
            *[
                OCVPSeqLayer(
                    token_dim=token_dim,
                    mlp_dim=mlp_dim,
                    n_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        self.pe = SinusoidalPositionalEncoding(
            d_model=token_dim, dropout=emb_dropout, max_len=input_buffer_size
        )

    def forward(self, slots: torch.Tensor, act_emb: torch.Tensor, mask=None) -> torch.Tensor:
        batch_size, sequence_length, num_slots, _ = slots.shape

        token_input = self.mlp_in(slots)
        act_token = self.act_proj(act_emb).unsqueeze(2)
        token_input = torch.cat((token_input, act_token), dim=2)
        time_encoded_input = self.pe(
            x=token_input,
            batch_size=batch_size,
            num_slots=num_slots + 1,
        )

        token_output = time_encoded_input
        for encoder in self.transformer_encoders:
            token_output = encoder(token_output, time_mask=mask)

        output = self.mlp_out(token_output[:, :, :-1])
        return slots + output if self.residual else output


class OCVPSeqLayer(nn.Module):
    def __init__(self, token_dim=1024, mlp_dim=2048, n_heads=16, dropout=0.1):
        super().__init__()
        self.object_encoder_block = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=n_heads,
            batch_first=True,
            norm_first=True,
            dim_feedforward=mlp_dim,
            dropout=dropout,
        )
        self.time_encoder_block = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=n_heads,
            batch_first=True,
            norm_first=True,
            dim_feedforward=mlp_dim,
            dropout=dropout,
        )
        # Inference ablations. "full" is the trained behaviour.
        self.spatial_mode = "full"
        self.temporal_mode = "full"

    def forward(self, inputs, time_mask=None):
        B, num_imgs, num_slots, dim = inputs.shape

        inputs = inputs.reshape(B * num_imgs, num_slots, dim)
        if self.spatial_mode == "full":
            object_encoded_out = self.object_encoder_block(inputs)
        elif self.spatial_mode == "self":
            object_encoded_out = self.object_encoder_block(
                inputs, src_mask=_self_mask(num_slots, inputs.device, inputs.dtype)
            )
        elif self.spatial_mode == "action":
            object_encoded_out = self.object_encoder_block(
                inputs, src_mask=_slot_action_mask(num_slots, inputs.device, inputs.dtype)
            )
        else:
            raise ValueError(
                f"spatial_mode must be one of {SPATIAL_MODES}, got {self.spatial_mode!r}"
            )
        object_encoded_out = object_encoded_out.reshape(B, num_imgs, num_slots, dim)

        object_encoded_out = object_encoded_out.transpose(1, 2)
        object_encoded_out = object_encoded_out.reshape(B * num_slots, num_imgs, dim)

        if self.temporal_mode == "full":
            time_src = _causal_mask(num_imgs, object_encoded_out.device, object_encoded_out.dtype)
        elif self.temporal_mode == "self":
            time_src = _self_mask(num_imgs, object_encoded_out.device, object_encoded_out.dtype)
        else:
            raise ValueError(
                f"temporal_mode must be one of {TEMPORAL_MODES}, got {self.temporal_mode!r}"
            )
        if time_mask is not None:
            expanded_mask = time_mask.unsqueeze(0).expand(B * num_slots, -1)
            object_encoded_out = self.time_encoder_block(
                object_encoded_out,
                src_mask=time_src,
                src_key_padding_mask=expanded_mask,
            )
        else:
            object_encoded_out = self.time_encoder_block(
                object_encoded_out,
                src_mask=time_src,
            )

        object_encoded_out = object_encoded_out.reshape(B, num_slots, num_imgs, dim)
        object_encoded_out = object_encoded_out.transpose(1, 2)
        return object_encoded_out


class SlotARPredictor(nn.Module):
    """ARPredictor-compatible interface: (B,T,K,D) + (B,T,act_emb_dim) -> (B,T,K,D)"""

    def __init__(self, ocvp_model: OCVPSeqDynamicsModel):
        super().__init__()
        self.ocvp = ocvp_model
        self.input_buffer_size = ocvp_model.input_buffer_size

    def forward(self, slots: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return self.ocvp(slots, act_emb)


def make_slot_ar_predictor(
    num_slots: int,
    slot_dim: int,
    act_emb_dim: int,
    input_buffer_size: int = 5,
    token_dim: int = 1024,
    mlp_dim: int = 2048,
    num_layers: int = 4,
    num_heads: int = 16,
    dim_head: int = 64,
    residual: bool = True,
    dropout: float = 0.1,
    emb_dropout: float = 0.0,
    **obsolete,  # zero_init_out in old configs: always on now
):
    if token_dim != num_heads * dim_head:
        token_dim = num_heads * dim_head
    ocvp = OCVPSeqDynamicsModel(
        num_slots=num_slots,
        slot_dim=slot_dim,
        act_emb_dim=act_emb_dim,
        token_dim=token_dim,
        mlp_dim=mlp_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        residual=residual,
        input_buffer_size=input_buffer_size,
        dropout=dropout,
        emb_dropout=emb_dropout,
    )
    return SlotARPredictor(ocvp)
