import math

import torch
import torch.nn as nn


from golewm.savi.corrector import Corrector
from golewm.savi.dynamics import TransformerPredictor
from golewm.savi.initializer import Learned, LearnedRandom
from golewm.savi.slot_encoder import SlotEncoder, init_slot_attention_, init_xavier_


class _TinySpatial(nn.Module):
    def __init__(self, feature_dim: int = 32, spatial_size: tuple[int, int] = (4, 4)):
        super().__init__()
        self.feature_dim = feature_dim
        self.spatial_size = spatial_size
        h, w = spatial_size
        self.proj = nn.Conv2d(3, feature_dim, kernel_size=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        h, w = self.spatial_size
        x = torch.nn.functional.adaptive_avg_pool2d(image, (h, w))
        x = self.proj(x)
        return x.flatten(2).transpose(1, 2)


def _make_encoder(
    temporal_recurrence: bool = False,
    action_dim: int | None = None,
) -> SlotEncoder:
    spatial = _TinySpatial()
    num_slots, slot_dim = 4, 32
    dynamics = None
    if temporal_recurrence:
        dynamics = TransformerPredictor(
            slot_dim=slot_dim, num_heads=4, mlp_size=64, action_dim=action_dim
        )
    return SlotEncoder(
        corrector=Corrector(
            num_slots=num_slots,
            slot_dim=slot_dim,
            feature_dim=spatial.feature_dim,
            input_feature_dim=spatial.feature_dim,
            num_iterations=2,
            num_iterations_recurrent=1,
        ),
        spatial_encoder=spatial,
        initializer=Learned(num_slots=num_slots, slot_dim=slot_dim),
        temporal_recurrence=temporal_recurrence,
        dynamics=dynamics,
    )


def _sequential_reference(
    encoder: SlotEncoder,
    images: torch.Tensor,
    actions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Previous per-frame loop semantics (both flag settings)."""
    batch_size, sequence_length = images.shape[:2]
    slots_list, masks_list, features_list = [], [], []
    prev_slots = None
    action_cond = (
        encoder.temporal_recurrence
        and encoder.dynamics is not None
        and getattr(encoder.dynamics, "action_embedding", None) is not None
    )
    for t in range(sequence_length):
        act_t = actions[:, t - 1] if action_cond and actions is not None and t > 0 else None
        slots, mask, features = encoder.encode_frame(
            images[:, t],
            prev_slots=prev_slots if encoder.temporal_recurrence else None,
            actions=act_t,
        )
        slots_list.append(slots)
        masks_list.append(mask)
        features_list.append(features)
        prev_slots = slots
    slots = torch.stack(slots_list, dim=1).reshape(
        batch_size, sequence_length, encoder.num_slots, encoder.slot_dim
    )
    slot_masks = torch.stack(masks_list, dim=1)
    features = torch.stack(features_list, dim=1)
    return slots, slot_masks, features


def test_nonrecurrent_batched_matches_sequential():
    torch.manual_seed(0)
    encoder = _make_encoder(temporal_recurrence=False)
    encoder.eval()
    images = torch.randn(2, 5, 3, 16, 16)

    with torch.no_grad():
        slots_new, masks_new, feats_new = encoder(images)
        slots_ref, masks_ref, feats_ref = _sequential_reference(encoder, images)

    assert torch.allclose(slots_new, slots_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(masks_new, masks_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(feats_new, feats_ref, atol=1e-6, rtol=1e-5)


def test_recurrent_forward_matches_sequential_reference():
    torch.manual_seed(1)
    encoder = _make_encoder(temporal_recurrence=True, action_dim=3)
    encoder.eval()
    images = torch.randn(2, 4, 3, 16, 16)
    actions = torch.randn(2, 4, 3)

    with torch.no_grad():
        slots_fwd, masks_fwd, feats_fwd = encoder(images, actions=actions)
        slots_ref, masks_ref, feats_ref = _sequential_reference(encoder, images, actions=actions)

    assert torch.allclose(slots_fwd, slots_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(masks_fwd, masks_ref, atol=1e-6, rtol=1e-5)
    assert torch.allclose(feats_fwd, feats_ref, atol=1e-6, rtol=1e-5)


def test_nonrecurrent_independent_of_previous_frame():
    torch.manual_seed(2)
    encoder = _make_encoder(temporal_recurrence=False)
    encoder.eval()
    images = torch.randn(1, 3, 3, 16, 16)
    images_alt = images.clone()
    images_alt[:, 0] = torch.randn_like(images_alt[:, 0])

    with torch.no_grad():
        slots_a, *_ = encoder(images)
        slots_b, *_ = encoder(images_alt)

    assert torch.allclose(slots_a[:, 1], slots_b[:, 1], atol=1e-6, rtol=1e-5)


def test_recurrent_depends_on_previous_frame():
    torch.manual_seed(3)
    encoder = _make_encoder(temporal_recurrence=True)
    encoder.eval()
    images = torch.randn(1, 3, 3, 16, 16)
    images_alt = images.clone()
    images_alt[:, 0] = torch.randn_like(images_alt[:, 0])

    with torch.no_grad():
        slots_a, *_ = encoder(images)
        slots_b, *_ = encoder(images_alt)

    assert not torch.allclose(slots_a[:, 1], slots_b[:, 1], atol=1e-5, rtol=1e-4)


def _xavier_uniform_bound(tensor: torch.Tensor) -> float:
    fan_in = tensor.shape[1]
    fan_out = tensor.shape[0]
    receptive = 1
    for size in tensor.shape[2:]:
        receptive *= size
    return math.sqrt(6.0 / (fan_in * receptive + fan_out * receptive))


def test_init_xavier_skips_slot_inits_and_keeps_layernorm():
    class _Mod(nn.Module):
        def __init__(self):
            super().__init__()
            self.initial_slots = nn.Parameter(torch.full((1, 2, 4), 3.0))
            self.slots_mu = nn.Parameter(torch.full((1, 1, 4), 4.0))
            self.slots_sigma = nn.Parameter(torch.full((1, 1, 4), 5.0))
            self.proj = nn.Linear(4, 4)
            self.norm = nn.LayerNorm(4)

    mod = _Mod()
    weight = mod.proj.weight.detach().clone()
    norm_weight = mod.norm.weight.detach().clone()
    init_xavier_(mod)
    assert torch.equal(mod.initial_slots, torch.full_like(mod.initial_slots, 3.0))
    assert torch.equal(mod.slots_mu, torch.full_like(mod.slots_mu, 4.0))
    assert torch.equal(mod.slots_sigma, torch.full_like(mod.slots_sigma, 5.0))
    assert torch.equal(mod.norm.weight, norm_weight)
    assert torch.equal(mod.norm.bias, torch.zeros_like(mod.norm.bias))
    assert torch.equal(mod.proj.bias, torch.zeros_like(mod.proj.bias))
    assert not torch.equal(mod.proj.weight, weight)


def _assert_uniform_not_xavier(param: torch.Tensor, slot_dim: int):
    limit = math.sqrt(6.0 / (1 + slot_dim))
    assert param.abs().max() <= limit + 1e-6
    assert param.abs().max() > _xavier_uniform_bound(param)


def test_learned_init_survives_slot_encoder():
    torch.manual_seed(0)
    encoder = _make_encoder()
    _assert_uniform_not_xavier(encoder.initializer.initial_slots, encoder.slot_dim)
    corrector = encoder.corrector
    assert torch.equal(corrector.norm_slot.weight, torch.ones_like(corrector.norm_slot.weight))
    assert torch.equal(corrector.norm_slot.bias, torch.zeros_like(corrector.norm_slot.bias))
    assert torch.equal(corrector.to_q.bias, torch.zeros_like(corrector.to_q.bias))
    assert torch.equal(corrector.gru.bias_ih, torch.zeros_like(corrector.gru.bias_ih))
    d = corrector.slot_dim  # GRUCell gate order: r, z, n; update gate z starts at gru_gate_bias
    expected_hh = torch.zeros_like(corrector.gru.bias_hh)
    expected_hh[d:2 * d] = corrector.gru_gate_bias
    assert torch.equal(corrector.gru.bias_hh, expected_hh)
    assert not corrector.mlp[-1].weight.any() and not corrector.mlp[-1].bias.any()
    hidden = corrector.gru.weight_hh
    eye = torch.eye(hidden.shape[1], dtype=hidden.dtype)
    assert torch.allclose(hidden.T @ hidden, eye, atol=1e-4)
    weight_ih = corrector.gru.weight_ih
    assert not torch.allclose(weight_ih.T @ weight_ih, torch.eye(weight_ih.shape[1]), atol=1e-3)


def test_learned_random_init_survives_slot_attention():
    torch.manual_seed(1)
    slot_dim = 32
    corrector = Corrector(
        num_slots=4,
        slot_dim=slot_dim,
        feature_dim=32,
        input_feature_dim=32,
        num_iterations=2,
    )
    initializer = LearnedRandom(num_slots=4, slot_dim=slot_dim)
    init_slot_attention_(corrector, initializer)
    _assert_uniform_not_xavier(initializer.slots_mu, slot_dim)
    _assert_uniform_not_xavier(initializer.slots_sigma, slot_dim)
