from pathlib import Path

import hydra
import pytest
import torch
from omegaconf import OmegaConf, open_dict

OmegaConf.register_new_resolver("eval", eval, replace=True)


from golewm.savi.corrector import Corrector
from golewm.savi.encoder import SaviCnnDecoder, SaviCnnEncoder
from golewm.savi.initializer import Learned
from golewm.savi.slot_encoder import SlotEncoder


def border_frame_depths(valid):
    """Depth of the fully invalid outer strips. valid: (H, W) bool, True = interior."""
    height, width = valid.shape
    top = 0
    while top < height and not bool(valid[top].any()):
        top += 1
    bottom = 0
    while bottom < height - top and not bool(valid[height - 1 - bottom].any()):
        bottom += 1
    left = 0
    while left < width and not bool(valid[:, left].any()):
        left += 1
    right = 0
    while right < width - left and not bool(valid[:, width - 1 - right].any()):
        right += 1
    return top, bottom, left, right


def _cnn_encoder(image_size: int = 64) -> SaviCnnEncoder:
    return SaviCnnEncoder(
        image_size=image_size,
        num_channels=[32, 32, 32, 32],
        kernel_sizes=[5, 5, 5, 5],
        strides=[1, 1, 1, 1],
    )


def _cnn_s2_encoder(image_size: int = 128) -> SaviCnnEncoder:
    return SaviCnnEncoder(
        image_size=image_size,
        num_channels=[32, 32, 32, 32],
        kernel_sizes=[3, 3, 3, 3],
        strides=[1, 2, 1, 1],
    )


def _make_slot_encoder(spatial_encoder) -> SlotEncoder:
    input_feature_dim = spatial_encoder.feature_dim
    feature_dim = 64 if input_feature_dim == 32 else input_feature_dim
    num_slots = 4
    return SlotEncoder(
        corrector=Corrector(
            num_slots=num_slots,
            slot_dim=128,
            feature_dim=feature_dim,
            input_feature_dim=input_feature_dim,
            num_iterations=2,
        ),
        spatial_encoder=spatial_encoder,
        initializer=Learned(num_slots=num_slots, slot_dim=128),
    )


@pytest.mark.parametrize("img_size", [64, 224])
def test_savi_cnn_encoder_output_shape(img_size):
    enc = _cnn_encoder(img_size)
    x = torch.randn(2, 3, img_size, img_size)
    out = enc(x)
    h, w = enc.spatial_size
    assert enc.feature_dim == 32
    assert out.shape == (2, h * w, 32)
    assert (h, w) == (img_size, img_size)


def test_savi_cnn_content_is_before_positional():
    enc = _cnn_encoder(16)
    x = torch.randn(2, 3, 16, 16)
    tokens, content = enc(x, return_content=True)
    h, w = enc.spatial_size
    with_pos = enc.positional_embedding(content.view(2, h, w, -1)).flatten(1, 2)
    assert tokens.shape == content.shape == (2, h * w, 32)
    assert torch.allclose(tokens, with_pos)
    content.sum().backward()
    assert enc.positional_embedding.projection.weight.grad is None
    assert enc.encoder[0].weight.grad.abs().sum() > 0

    encoder = _make_slot_encoder(_cnn_encoder(16))
    images = torch.randn(2, 3, 3, 16, 16)
    slots, masks, features, content = encoder(images, return_content=True)
    assert features.shape == content.shape == (2, 3, 16 * 16, 32)
    assert not torch.allclose(features, content)


def test_savi_cnn_s2_encoder_output_shape():
    enc = _cnn_s2_encoder(128)
    x = torch.randn(2, 3, 128, 128)
    out = enc(x)
    assert enc.feature_dim == 32
    assert enc.spatial_size == (64, 64)
    assert out.shape == (2, 64 * 64, 32)


@pytest.mark.parametrize(
    "spatial_encoder, img_size",
    [
        (_cnn_encoder(64), 64),
        (_cnn_s2_encoder(128), 128),
    ],
)
def test_slot_encoder_forward(spatial_encoder, img_size):
    model = _make_slot_encoder(spatial_encoder)
    images = torch.randn(2, 3, 3, img_size, img_size)
    slots, masks, features = model(images)
    h, w = spatial_encoder.spatial_size
    assert slots.shape == (2, 3, 4, 128)
    assert masks.shape == (2, 3, 4, 1, h, w)
    assert features.shape == (2, 3, h * w, spatial_encoder.feature_dim)


def test_objc_lewm_hydra_instantiate_cnn():
    config_dir = str(Path(__file__).resolve().parents[1] / "config" / "train")
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = hydra.compose(
            config_name="golewm",
            overrides=[
                "data=pusht",
                "img_size=64",
                "model/spatial@model.encoder=cnn",
                "model.action_encoder.input_dim=4",
            ],
        )
    model = hydra.utils.instantiate(cfg.model)
    from golewm.model import GOLeWM
    assert isinstance(model, GOLeWM)
    assert cfg.loss.contrastive.weight == 2e-3
    assert cfg.loss.contrastive.temperature == 0.1
    assert cfg.loss.contrastive.cnn_content_layer == 1
    assert cfg.loss.contrastive.ramp == 0.1
    assert model.contrastive_proj.net[0].in_features == 64
    assert model.contrastive_proj.net[0].out_features == 64
    assert model.contrastive_proj.net[-1].out_features == 32
    x = torch.randn(1, 2, 3, 64, 64)
    out = model.encode({"pixels": x, "action": torch.zeros(1, 2, 4)})
    assert out["emb"].shape == (1, 2, 192)
    assert out["slot_masks"].shape[2:] == (3, 1, 32, 32)
    assert out["features"].shape == (1, 2, 32 * 32, 64)


def test_legacy_inverse_head_config_is_ignored():
    config_dir = str(Path(__file__).resolve().parents[1] / "config" / "train")
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = hydra.compose(
            config_name="golewm",
            overrides=["img_size=64", "model.action_encoder.input_dim=4"],
        )
    with open_dict(cfg.model):
        cfg.model.inverse_head = {
            "_target_": "golewm.module.InverseDynamicsHead",
            "embed_dim": 192,
            "action_block_dim": 4,
        }
        cfg.model.mix_early_features = 0.0
    model = hydra.utils.instantiate(cfg.model)
    from golewm.model import GOLeWM
    assert isinstance(model, GOLeWM)
    assert "inverse_head" not in dict(model.named_modules())


def test_legacy_zero_sink_slots_config_still_constructs():
    corrector = Corrector(num_slots=2, num_sink_slots=0, slot_dim=8, feature_dim=8, num_iterations=1)
    assert corrector.num_slots == 2
    assert not hasattr(corrector, "num_sink_slots")


def test_contrast_valid_mask_matches_receptive_field():
    from golewm.savi.encoder import cnn_receptive_valid, contrast_valid_mask

    for image_size in (64, 224):
        raw_s2 = cnn_receptive_valid(_cnn_s2_encoder(image_size), image_size)
        assert border_frame_depths(raw_s2) == (3, 3, 3, 3)
        assert border_frame_depths(contrast_valid_mask(_cnn_s2_encoder(image_size), image_size)) == (4, 4, 4, 4)

        raw = cnn_receptive_valid(_cnn_encoder(image_size), image_size)
        assert border_frame_depths(raw) == (8, 8, 8, 8)
        applied = contrast_valid_mask(_cnn_encoder(image_size), image_size)
        top, bottom, left, right = border_frame_depths(applied)
        assert (top, bottom, left, right) == (9, 9, 9, 9)
        height, width = applied.shape
        assert applied[top : height - bottom, left : width - right].all()


def test_pool_attention_content_ignores_border():
    from golewm.model import attention_interior_mass, pool_attention_content

    features = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [5.0, 5.0]]]])
    masks = torch.zeros(1, 1, 1, 1, 1, 3)
    masks[0, 0, 0, 0, 0] = torch.tensor([0.25, 0.75, 4.0])
    valid = torch.tensor([[True, True, False]])
    content = pool_attention_content(features, masks, valid)
    expected = (0.25 * features[0, 0, 0] + 0.75 * features[0, 0, 1]) / 1.0
    assert torch.allclose(content[0, 0, 0], expected)

    frac, keep = attention_interior_mass(masks, valid)
    assert keep.item()
    assert abs(frac.item() - 1.0 / 5.0) < 1e-5

    border_only = torch.zeros_like(masks)
    border_only[0, 0, 0, 0, 0, 2] = 1.0
    _, empty = attention_interior_mass(border_only, valid)
    assert not empty.item()
    pooled = pool_attention_content(features, border_only, valid)
    assert torch.allclose(pooled, torch.zeros_like(pooled))


def test_temporal_content_nce_drops_empty_interior():
    from golewm.model import temporal_content_nce

    content = torch.randn(2, 2, 3, 4, requires_grad=True)
    keep = torch.ones(2, 2, 3, dtype=torch.bool)
    keep[:, :, 0] = False
    loss, _ = temporal_content_nce(torch.nn.Identity(), content, keep=keep)
    changed = content.detach().clone()
    changed[:, :, 0] = torch.randn_like(changed[:, :, 0])
    loss_changed, _ = temporal_content_nce(torch.nn.Identity(), changed, keep=keep)
    assert torch.allclose(loss, loss_changed)

    full, _ = temporal_content_nce(torch.nn.Identity(), content.detach(), keep=torch.ones_like(keep))
    unmasked, _ = temporal_content_nce(torch.nn.Identity(), content.detach())
    assert torch.allclose(full, unmasked)

    loss.backward()
    assert torch.count_nonzero(content.grad[:, :, 0]) == 0
    assert torch.count_nonzero(content.grad[:, :, 1]) > 0

    empty_keep = torch.zeros_like(keep)
    loss_empty, _ = temporal_content_nce(torch.nn.Identity(), content.detach(), keep=empty_keep)
    assert loss_empty.item() == 0.0
    assert torch.isfinite(loss_empty)








def test_preg_agg_projector_does_not_commute_with_pooling():
    from golewm.model import pool_attention_content, temporal_content_nce

    torch.manual_seed(0)
    b, t, n, k, d = 2, 3, 4, 2, 8
    feats = torch.randn(b, t, n, d)
    masks = torch.rand(b, t, k, 1, 1, n)
    phi = torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.GELU())
    local = phi(feats.reshape(b * t * n, d)).reshape(b, t, n, d)
    pooled = pool_attention_content(local, masks)
    after = phi(pool_attention_content(feats, masks).reshape(b * t * k, d)).reshape(b, t, k, d)
    assert pooled.shape == (b, t, k, d)
    assert not torch.allclose(pooled, after)
    loss, _ = temporal_content_nce(torch.nn.Identity(), pooled, temperature=0.1)
    loss.backward()
    assert phi[0].weight.grad is not None
    assert phi[0].weight.grad.abs().sum() > 0


def test_pool_attention_content():
    from golewm.model import pool_attention_content

    features = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]])
    masks = torch.zeros(1, 1, 2, 1, 1, 3)
    masks[0, 0, 0, 0, 0] = torch.tensor([0.25, 0.75, 0.0])
    masks[0, 0, 1, 0, 0] = torch.tensor([0.0, 0.0, 2.0])
    content = pool_attention_content(features, masks)
    expected0 = (0.25 * features[0, 0, 0] + 0.75 * features[0, 0, 1]) / 1.0
    assert content.shape == (1, 1, 2, 2)
    assert torch.allclose(content[0, 0, 0], expected0)
    assert torch.allclose(content[0, 0, 1], features[0, 0, 2])


def test_temporal_content_nce_simplex_does_not_saturate():
    from golewm.model import temporal_content_nce

    s3 = 3 ** 0.5 / 2
    simplex = torch.tensor([[1.0, 0.0], [-0.5, s3], [-0.5, -s3]])
    content = simplex.view(1, 1, 3, 2).expand(2, 2, 3, 2).contiguous()
    loss, diag = temporal_content_nce(torch.nn.Identity(), content)
    sharp, _ = temporal_content_nce(torch.nn.Identity(), content, temperature=0.1)
    # Identical equiangular frames: positive cosine 1, hardest negative -0.5.
    # τ=1 keeps the softmax alive; τ=0.1 collapses it.
    assert loss > 0.2
    assert sharp < 1e-5
    assert torch.allclose(diag["contrast_margin"], torch.tensor(1.5), atol=1e-5)


def test_temporal_content_nce_adjacent_negatives():
    from golewm.model import temporal_content_nce

    B, T, K = 4, 2, 3
    tau = 0.2
    content = torch.eye(K).view(1, 1, K, K).expand(B, T, K, K).contiguous()
    proj = torch.nn.Identity()
    loss, diag = temporal_content_nce(proj, content, temperature=tau)
    pos_logit = 1.0 / tau
    # Different slot indices, every sequence and timestep.
    expected = torch.log(torch.tensor(pos_logit).exp() + B * T * (K - 1)) - pos_logit
    assert torch.allclose(loss, expected, atol=1e-5)
    assert torch.allclose(diag["contrast_margin"], torch.tensor(1.0), atol=1e-5)

    one = content[:1]
    loss_one, _ = temporal_content_nce(proj, one, temperature=tau)
    one_expected = torch.log(torch.tensor(pos_logit).exp() + T * (K - 1)) - pos_logit
    # A single sequence has no cross-sequence positives, so that half of the mean is zero.
    assert torch.allclose(loss_one, 0.5 * one_expected, atol=1e-5)


def test_contrastive_coeff_ramp():
    from train import _contrastive_coeff

    weight = 0.01
    assert _contrastive_coeff(weight, 0.0, 0, 100) == weight
    assert _contrastive_coeff(weight, 0.1, 0, 100) == 0.0
    assert _contrastive_coeff(weight, 0.1, 5, 100) == weight * 0.5
    assert _contrastive_coeff(weight, 0.1, 10, 100) == weight
    assert _contrastive_coeff(weight, 0.1, 50, 100) == weight
    assert _contrastive_coeff(weight, 0.1, 0, float("inf")) == weight


def test_unified_content_nce_all_negatives():
    from golewm.model import temporal_content_nce

    tau = 0.5
    content = torch.eye(2).view(1, 1, 2, 2).expand(2, 2, 2, 2).contiguous().requires_grad_()
    loss, diag = temporal_content_nce(
        torch.nn.Identity(), content, temperature=tau
    )
    # Negatives: the other slot index at every (b, t), so B * T = 4, all cosine 0.
    per_pair = torch.log(torch.exp(torch.tensor(1.0 / tau)) + 4) - 1.0 / tau
    assert torch.allclose(diag["contrast_loss_cross"], per_pair, atol=1e-5)
    assert torch.allclose(diag["contrast_loss_within"], per_pair, atol=1e-5)
    assert torch.allclose(loss, per_pair, atol=1e-5)
    assert torch.allclose(diag["contrast_margin"], torch.tensor(1.0), atol=1e-5)
    loss.backward()
    assert content.grad is not None and content.grad.abs().sum() > 0


def test_unified_content_nce_cross_within_sum():
    from golewm.model import temporal_content_nce

    tau = 1.0
    eye = torch.eye(2)
    # Sequence 1 swaps the slot directions: its slot 0 points where slot 1 of sequence 0 does.
    swapped = torch.stack([eye.expand(2, 2, 2), eye.flip(0).expand(2, 2, 2)]).contiguous()
    e = torch.exp(torch.tensor(1.0))
    # Anchor slot 0 (e0): negatives are slot 1 everywhere: two with cos 0, two with cos 1.
    q = torch.log(2 + 2 * e)
    within = torch.log(e + 2 + 2 * e) - 1.0
    cross = torch.log(1 + 2 + 2 * e)
    loss, diag = temporal_content_nce(
        torch.nn.Identity(), swapped, temperature=tau
    )
    assert torch.allclose(diag["contrast_loss_within"], within, atol=1e-5)
    assert torch.allclose(diag["contrast_loss_cross"], cross, atol=1e-5)
    assert torch.allclose(loss, 0.5 * (within + cross), atol=1e-5)
    assert torch.allclose(torch.nn.functional.softplus(q - 1.0), within, atol=1e-5)

    single_t = torch.stack([eye, eye.flip(0)]).unsqueeze(1).contiguous()
    loss_t1, diag_t1 = temporal_content_nce(
        torch.nn.Identity(), single_t, temperature=tau
    )
    assert diag_t1["contrast_loss_within"].item() == 0.0
    assert torch.allclose(loss_t1, 0.5 * torch.log(2 + e), atol=1e-5)


def test_unified_content_nce_drops_empty_and_singleton():
    from golewm.model import temporal_content_nce

    content = torch.randn(2, 2, 3, 4, requires_grad=True)
    keep = torch.ones(2, 2, 3, dtype=torch.bool)
    keep[:, :, 0] = False
    loss, _ = temporal_content_nce(
        torch.nn.Identity(), content, keep=keep
    )
    changed = content.detach().clone()
    changed[:, :, 0] = torch.randn_like(changed[:, :, 0])
    loss_changed, _ = temporal_content_nce(
        torch.nn.Identity(), changed, keep=keep
    )
    assert torch.allclose(loss, loss_changed)
    loss.backward()
    assert torch.count_nonzero(content.grad[:, :, 0]) == 0
    assert torch.count_nonzero(content.grad[:, :, 1]) > 0

    empty_keep = torch.zeros_like(keep)
    loss_empty, _ = temporal_content_nce(
        torch.nn.Identity(), content.detach(), keep=empty_keep
    )
    assert loss_empty.item() == 0.0
    assert torch.isfinite(loss_empty)

    singleton, diag = temporal_content_nce(
        torch.nn.Identity(), torch.randn(1, 1, 2, 4)
    )
    assert singleton.item() == 0.0
    assert torch.isfinite(singleton)
    assert diag["contrast_loss_cross"].item() == 0.0
    assert diag["contrast_loss_within"].item() == 0.0


def test_slot_ar_predictor_causal_time_attention():
    from golewm.savi.dynamics import make_slot_ar_predictor

    predictor = make_slot_ar_predictor(
        num_slots=3,
        slot_dim=128,
        act_emb_dim=192,
        input_buffer_size=5,
        num_layers=2,
        num_heads=4,
        dim_head=32,
        token_dim=128,
        mlp_dim=256,
    )
    predictor.eval()
    slots = torch.randn(2, 4, 3, 128)
    act_emb = torch.randn(2, 4, 192)
    with torch.no_grad():
        pred = predictor(slots, act_emb)
        slots_perturbed = slots.clone()
        slots_perturbed[:, 2:, :, :] = torch.randn_like(slots_perturbed[:, 2:, :, :])
        pred_perturbed = predictor(slots_perturbed, act_emb)

    for t in range(2):
        assert torch.allclose(pred[:, : t + 1], pred_perturbed[:, : t + 1], atol=1e-5)


def test_savi_cnn_decoder_output_shape():
    decoder = SaviCnnDecoder(
        image_size=(32, 32),
        num_channels=[16, 16],
        kernel_sizes=[5, 5],
        strides=[1, 1],
        in_channels=8,
    )
    slots = torch.randn(2, 4, 8)
    rgbs, masks = decoder(slots)
    assert rgbs.shape == (2, 4, 3, 32, 32)
    assert masks.shape == (2, 4, 1, 32, 32)
    assert torch.allclose(masks.sum(dim=1), torch.ones(2, 1, 32, 32), atol=1e-5)
    assert torch.isfinite(rgbs).all()


@pytest.mark.parametrize("config_name", ["golewm"])
def test_rgb_recon_attach_and_backward(config_name):
    from golewm.model import rgb_reconstruction_loss
    from train import _attach_rgb_decoder

    config_dir = str(Path(__file__).resolve().parents[1] / "config" / "train")
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = hydra.compose(
            config_name=config_name,
            overrides=[
                "data=pusht",
                "img_size=64",
                "model/spatial@model.encoder=cnn",
                "model.action_encoder.input_dim=4",
                "loss.rgb_recon.enabled=true",
                "loss.rgb_recon.image_size=16",
                "loss.rgb_recon.num_channels=[8,8]",
                "loss.rgb_recon.kernel_sizes=[3,3]",
                "loss.rgb_recon.strides=[1,1]",
            ],
        )
    model = hydra.utils.instantiate(cfg.model)
    assert model.rgb_decoder is None
    _attach_rgb_decoder(model, cfg)
    assert model.rgb_decoder is not None
    x = torch.randn(1, 2, 3, 64, 64)
    out = model.encode({"pixels": x, "action": torch.zeros(1, 2, 4)})
    loss = rgb_reconstruction_loss(model.rgb_decoder, out["slots"], x)
    assert loss.ndim == 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.rgb_decoder.parameters())


def test_slot_spatial_descriptor_centroid_and_anisotropy():
    from golewm.model import slot_spatial_descriptor

    masks = torch.zeros(1, 1, 1, 1, 4, 4)
    masks[0, 0, 0, 0, 0, 1] = 1
    q, mass, _ = slot_spatial_descriptor(masks)
    assert q.shape == (1, 1, 1, 6)
    x = 1.5 / 4 * 2 - 1
    y = 0.5 / 4 * 2 - 1
    assert torch.allclose(q[0, 0, 0, 0], torch.tensor(x), atol=1e-4)
    assert torch.allclose(q[0, 0, 0, 1], torch.tensor(y), atol=1e-4)
    assert torch.allclose(mass, torch.tensor(1 / 16), atol=1e-5)
    assert torch.allclose(q[0, 0, 0, 5], torch.log(mass + 1e-6), atol=1e-5)

    bar = torch.zeros(1, 2, 1, 1, 5, 5)
    bar[:, :, :, :, 2, :] = 1
    q_bar, _, _ = slot_spatial_descriptor(bar)
    assert q_bar[0, 0, 0, 0].abs() < 1e-4
    assert q_bar[0, 0, 0, 1].abs() < 1e-4
    assert q_bar[0, 0, 0, 3] > 0.9
    assert q_bar[0, 0, 0, 4].abs() < 1e-4


def test_cnn_content_layer_selects_block_and_resizes():
    enc = SaviCnnEncoder(
        image_size=32,
        num_channels=[8, 16, 16, 32],
        kernel_sizes=[3, 3, 3, 3],
        strides=[2, 2, 1, 1],
        content_layer=0,
    )
    x = torch.randn(2, 3, 32, 32)
    tokens, content = enc(x, return_content=True)
    h, w = enc.spatial_size
    assert (h, w) == (8, 8)
    assert tokens.shape == (2, h * w, 32)
    assert content.shape == (2, h * w, 8)
    early = enc.encoder[:2](x)
    assert early.shape[-2:] == (16, 16)
    pooled = torch.nn.functional.adaptive_avg_pool2d(early, (h, w))
    assert torch.allclose(content, pooled.permute(0, 2, 3, 1).flatten(1, 2))

    last = SaviCnnEncoder(
        image_size=32,
        num_channels=[8, 16, 16, 32],
        kernel_sizes=[3, 3, 3, 3],
        strides=[2, 2, 1, 1],
    )
    _, content_last = last(x, return_content=True)
    manual = last.encoder(x).permute(0, 2, 3, 1).flatten(1, 2)
    assert torch.allclose(content_last, manual)
    explicit = SaviCnnEncoder(
        image_size=32,
        num_channels=[8, 16, 16, 32],
        kernel_sizes=[3, 3, 3, 3],
        strides=[2, 2, 1, 1],
        content_layer=3,
    )
    explicit.load_state_dict(last.state_dict())
    _, content_3 = explicit(x, return_content=True)
    assert torch.allclose(content_3, content_last)
    with pytest.raises(ValueError, match="content_layer"):
        SaviCnnEncoder(32, [8, 16], [3, 3], [1, 1], content_layer=2)


def test_legacy_contrastive_checkpoint_maps_onto_pre_agg_head():
    config_dir = str(Path(__file__).resolve().parents[1] / "config" / "train")
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = hydra.compose(
            config_name="golewm",
            overrides=["img_size=32", "model.action_encoder.input_dim=2", "viz.slot_masks.enabled=false"],
        )
    torch.manual_seed(0)
    model = hydra.utils.instantiate(cfg.model)
    legacy = {}
    for key, value in model.state_dict().items():
        if key.startswith("contrastive_proj.net.0."):
            legacy["preg_agg_projector.local.0." + key.split("net.0.", 1)[1]] = value.clone()
        elif key.startswith("contrastive_proj.net.3."):
            legacy["preg_agg_projector.out." + key.split("net.3.", 1)[1]] = value.clone()
        elif not key.startswith("contrastive_proj."):
            legacy[key] = value.clone()
    legacy["spatial_head.weight"] = torch.zeros(6, 128)
    legacy["inverse_head.net.0.weight"] = torch.zeros(8, 8)
    legacy["contrastive_proj.net.0.weight"] = torch.randn(128, 32)
    legacy["contrastive_proj.net.0.bias"] = torch.randn(128)
    legacy["contrastive_proj.net.3.weight"] = torch.randn(32, 128)
    legacy["contrastive_proj.net.3.bias"] = torch.randn(32)
    torch.manual_seed(1)
    fresh = hydra.utils.instantiate(cfg.model)
    fresh.load_state_dict(legacy, strict=True)
    assert torch.equal(fresh.contrastive_proj.net[0].weight, model.contrastive_proj.net[0].weight)
    assert torch.equal(fresh.contrastive_proj.net[3].weight, model.contrastive_proj.net[3].weight)
    assert torch.equal(fresh.encoder.state_dict()["corrector.to_q.weight"], model.encoder.corrector.to_q.weight)

