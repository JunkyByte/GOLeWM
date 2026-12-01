from pathlib import Path
from types import SimpleNamespace

import hydra
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

OmegaConf.register_new_resolver("eval", eval, replace=True)

ROOT = Path(__file__).resolve().parents[1]

from golewm.module import SIGReg
from golewm.model import GOLeWM
from train import _attach_rgb_decoder, grad_route, lejepa_forward


def _build(extra=()):
    with initialize_config_dir(str(ROOT / "config" / "train"), version_base=None):
        cfg = compose(
            config_name="golewm",
            overrides=["img_size=64", "viz.slot_masks.enabled=false", *extra],
        )
    with open_dict(cfg):
        cfg.model.action_encoder.input_dim = 2
    return cfg, hydra.utils.instantiate(cfg.model)


class _Stub:
    def __init__(self, model, step, total=100):
        self.model = model
        self.sigreg = SIGReg(knots=17, num_proj=32)
        self.global_step = step
        self.trainer = SimpleNamespace(estimated_stepping_batches=total, is_global_zero=True)
        self.logged = {}

    def log_dict(self, d, **kw):
        self.logged.update(d)


def _run(only=None, step=100, extra=()):
    """Forward ocvp_forward; `only` in {slot, global, None} zeroes the other loss terms."""
    over = ["loss.contrastive.weight=0.0", *extra]
    if only == "slot":
        over += ["loss.global_jepa.weight=0.0", "loss.sigreg.weight=0.0"]
    if only == "global":
        over += ["loss.slot.weight=0.0"]
    cfg, model = _build(over)
    model.train()
    stub = _Stub(model, step)
    batch = {"pixels": torch.randn(4, 4, 3, 64, 64), "action": torch.randn(4, 4, 2)}
    out = lejepa_forward(stub, batch, "fit", cfg)
    return model, out, stub


def _has_grad(module):
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_grad_route():
    x = torch.randn(3, requires_grad=True)
    y = grad_route(x, 0.25)
    torch.testing.assert_close(y, x)
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.full((3,), 0.25))


def test_default_config():
    cfg, model = _build()
    assert isinstance(model, GOLeWM)
    s = cfg.loss.slot
    assert (s.type, s.alpha, s.beta) == ("relative", 0.1, 0.0)
    assert cfg.loss.global_jepa.weight > 0 and cfg.loss.sigreg.weight > 0


def test_detached_slot_loss_does_not_reach_encoder():
    model, out, _ = _run(only="slot", extra=["loss.slot.alpha=0"])
    out["loss"].backward()
    assert _has_grad(model.predictor)
    assert not _has_grad(model.encoder)
    assert not _has_grad(model.slot_aggregator)
    assert not _has_grad(model.global_predictor)


def test_attached_slot_loss_reaches_encoder():
    model, out, _ = _run(only="slot")
    out["loss"].backward()
    assert _has_grad(model.predictor)
    assert _has_grad(model.encoder)


def test_target_only_gradient():
    # alpha=0, beta=1: the encoder is reached through the target only.
    model, out, _ = _run(only="slot", extra=["loss.slot.alpha=0", "loss.slot.beta=1.0"])
    out["loss"].backward()
    assert _has_grad(model.encoder)


def test_global_loss_trains_encoder_not_ocvp():
    model, out, _ = _run(only="global")
    out["loss"].backward()
    assert _has_grad(model.encoder)
    assert _has_grad(model.global_predictor)
    assert _has_grad(model.projector)
    assert not _has_grad(model.predictor)


def test_rgb_baseline_trains_slot_contrastive_and_decoder():
    cfg, model = _build(
        [
            "loss.global_jepa.weight=0.0",
            "loss.sigreg.weight=0.0",
            "loss.rgb_recon.enabled=true",
            "loss.rgb_recon.image_size=16",
            "loss.rgb_recon.num_channels=[8,8]",
            "loss.rgb_recon.kernel_sizes=[3,3]",
            "loss.rgb_recon.strides=[1,1]",
        ],
    )
    _attach_rgb_decoder(model, cfg)
    model.train()
    stub = _Stub(model, 100)
    batch = {"pixels": torch.randn(4, 4, 3, 64, 64), "action": torch.randn(4, 4, 2)}
    out = lejepa_forward(stub, batch, "fit", cfg)
    assert "pred_loss" in out and "contrastive_loss" in out and "rgb_loss" in out
    assert "global_loss" in out
    out["loss"].backward()
    assert _has_grad(model.predictor)
    assert _has_grad(model.contrastive_proj)
    assert _has_grad(model.rgb_decoder)
    assert not _has_grad(model.global_predictor)


def test_aux_losses_shared_with_objc_path():
    _, out, _ = _run(extra=["loss.contrastive.weight=1e-2"])
    assert "contrastive_loss" in out
    out["loss"].backward()


def test_plan_with_global_uses_embedding_predictor():
    _, model = _build()
    model.eval()
    model.plan_with_global = True
    called = {"slot": 0, "global": 0}
    slot_fwd, glob_fwd = model.predictor.forward, model.global_predictor.forward

    def slot(*args, **kwargs):
        called["slot"] += 1
        return slot_fwd(*args, **kwargs)

    def glob(*args, **kwargs):
        called["global"] += 1
        return glob_fwd(*args, **kwargs)

    model.predictor.forward = slot
    model.global_predictor.forward = glob
    B, S, H, T = 2, 3, 3, 5
    info = {
        "pixels": torch.randn(B, S, H, 3, 64, 64),
        "action": torch.randn(B, S, H, 2),
        "goal": torch.randn(B, S, 1, 3, 64, 64),
    }
    cost = model.get_cost(info, torch.randn(B, S, T, 2))
    assert called["global"] > 0 and called["slot"] == 0
    assert "predicted_emb" in info and "predicted_slots" not in info
    assert "predict" not in model.__dict__
    pred = info["predicted_emb"][..., -1:, :]
    goal = info["goal_emb"][..., -1:, :].expand_as(pred)
    expected = torch.nn.functional.mse_loss(pred, goal, reduction="none").sum(dim=(2, 3))
    torch.testing.assert_close(cost, expected)


def test_global_result_path_uses_model_suffix():
    from eval import with_global_model

    out = with_global_model(
        Path("outputs/results/final/ocvp-c/pusht/seed_42.json"), "ocvp-c"
    )
    assert out == Path("outputs/results/final/ocvp-c_global/pusht/seed_42.json")
    videos = with_global_model(Path("/cache/ocvp-c"), "ocvp-c")
    assert videos == Path("/cache/ocvp-c_global")


def test_rollout_cost_is_slot_l2():
    _, model = _build()
    model.eval()
    B, S, H, T = 2, 3, 3, 5
    info = {
        "pixels": torch.randn(B, S, H, 3, 64, 64),
        "action": torch.randn(B, S, H, 2),
        "goal": torch.randn(B, S, 1, 3, 64, 64),
    }
    actions = torch.randn(B, S, T, 2)
    out = model.rollout(dict(info), actions, history_size=H)
    assert "predicted_emb" not in out
    assert out["predicted_slots"].shape[:3] == (B, S, T + 1)
    cost = model.get_cost(info, actions)
    goal = model.encode({"pixels": info["goal"][:, 0], "action": info["action"][:, 0]})
    goal_slots = goal["slots"][:, None, -1:].expand_as(out["predicted_slots"])
    expected = torch.nn.functional.mse_loss(
        out["predicted_slots"][..., -1:, :, :],
        goal_slots[..., -1:, :, :],
        reduction="none",
    ).mean(dim=(2, 3, 4))
    torch.testing.assert_close(cost, expected)

    model.cost_ignore_slot = 1
    dropped = model.get_cost(dict(info), actions)
    keep = [i for i in range(goal_slots.shape[-2]) if i != 1]
    expected_drop = torch.nn.functional.mse_loss(
        out["predicted_slots"][..., -1:, keep, :],
        goal_slots[..., -1:, keep, :],
        reduction="none",
    ).mean(dim=(2, 3, 4))
    torch.testing.assert_close(dropped, expected_drop)

    model.cost_ignore_slot = (0, 2)
    pair = model.get_cost(dict(info), actions)
    keep = [i for i in range(goal_slots.shape[-2]) if i not in (0, 2)]
    expected_pair = torch.nn.functional.mse_loss(
        out["predicted_slots"][..., -1:, keep, :],
        goal_slots[..., -1:, keep, :],
        reduction="none",
    ).mean(dim=(2, 3, 4))
    torch.testing.assert_close(pair, expected_pair)


def test_normalized_initializer_trains():
    model, out, _ = _run(extra=["loss.contrastive.weight=1e-2", "model.encoder.initializer.normalize=true"])
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert _has_grad(model.encoder)
