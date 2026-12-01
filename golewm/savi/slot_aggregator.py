import torch
from torch import Tensor, nn
from torch.nn import Dropout, Linear, Module, MultiheadAttention, RMSNorm


class TransformerEncoderLayer(Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = Linear(d_model, dim_feedforward)
        self.dropout = Dropout(dropout)
        self.linear2 = Linear(dim_feedforward, d_model)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.dropout1 = Dropout(dropout)
        self.dropout2 = Dropout(dropout)
        self.activation = nn.SiLU()

    def forward(self, src: Tensor) -> Tensor:
        x = src
        x = x + self._sa_block(self.norm1(x))
        x = x + self._ff_block(self.norm2(x))
        return x

    def _sa_block(self, x: Tensor) -> Tensor:
        x = self.self_attn(x, x, x, need_weights=False)[0]
        return self.dropout1(x)

    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.dropout2(x)


class SlotAggregator(nn.Module):
    def __init__(
        self,
        num_slots: int,
        slot_dim: int,
        token_dim: int,
        num_heads: int,
        num_layers: int,
        hidden_dim: int,
        num_register_tokens: int = 1,
        dropout: float = 0.0,
        **obsolete,
    ) -> None:
        super().__init__()
        if obsolete.pop("use_positional_encoding", False) or obsolete:
            raise TypeError(f"SlotAggregator got unsupported options: {sorted(obsolete)}")
        self.num_slots = num_slots
        self.num_register_tokens = num_register_tokens
        self.token_dim = token_dim

        self.blocks = nn.Sequential(
            *[
                TransformerEncoderLayer(
                    d_model=token_dim,
                    nhead=num_heads,
                    dim_feedforward=hidden_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.out_and_register_tokens = nn.Parameter(
            torch.empty(1, 1, num_register_tokens + 1, token_dim)
        )
        nn.init.xavier_uniform_(self.out_and_register_tokens)
        self.slot_projection = nn.Linear(slot_dim, token_dim)

    def forward(self, slots: Tensor) -> Tensor:
        batch_size, sequence_length, num_slots, _ = slots.shape
        tokens = self.slot_projection(slots)
        special = self.out_and_register_tokens.expand(batch_size, sequence_length, -1, -1)
        tokens = torch.cat([tokens, special], dim=2)
        tokens = tokens.reshape(batch_size * sequence_length, -1, self.token_dim)
        tokens = self.blocks(tokens)
        tokens = tokens.reshape(batch_size, sequence_length, -1, self.token_dim)
        return tokens[:, :, -1, :]
