import os
import re
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import torch.nn.functional as F
import wandb
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict

from golewm.module import SIGReg
from golewm.model import (
    attention_interior_mass,
    decode_rgb_reconstruction,
    pool_attention_content,
    temporal_content_nce,
)
from golewm.savi.encoder import SaviCnnDecoder
from golewm.savi.slot_metrics import (
    compute_slot_stats,
    compute_slot_vector_stats,
)
from golewm.savi.visualizations import visualize_rgb_decoder, visualize_slot_attention
from golewm.utils import get_column_normalizer, get_img_preprocessor, harden_logger_save, SaveCkptCallback


def _contrastive_coeff(weight, ramp, step, total):
    if ramp <= 0:
        return weight
    u = 1.0 if total == float("inf") else min(step / total, 1.0)
    return weight * min(1.0, u / ramp)


def _contrastive(self, feats, masks, valid, temperature, effective_weight):
    """Index contrastive: pooled slot content classified by slot index.

    Projector MLP: first layers per pixel (before pooling), last layer on the pooled content.
    """
    proj = self.model.contrastive_proj
    pre, last = proj.net[:-1], proj.net[-1]
    b, t, n, d = feats.shape
    feats = pre(feats.reshape(b * t * n, d)).reshape(b, t, n, -1)
    content = pool_attention_content(feats, masks, valid)
    _, keep = attention_interior_mass(masks, valid)
    loss, diag = temporal_content_nce(
        last,
        content,
        temperature=temperature,
        keep=keep,
    )
    diag["contrastive_weight"] = loss.detach().new_tensor(float(effective_weight))
    return loss, diag


def _log_diag(self, stage, metrics):
    if not metrics:
        return
    self.log_dict(
        {f"{stage}_diagnostics/{k}": v for k, v in metrics.items()},
        on_step=True,
        sync_dist=True,
    )


def _make_sigreg(cfg):
    return SIGReg(**OmegaConf.to_container(cfg.loss.sigreg.kwargs, resolve=True))


def _log_wandb_images(self, images: dict):
    for logger in self.trainer.loggers:
        if isinstance(logger, WandbLogger):
            for key, img in images.items():
                logger.log_image(key, [img], step=self.global_step)
            return
    if wandb.run is not None:
        wandb.log({k: wandb.Image(v) for k, v in images.items()}, step=self.global_step)


def _grad_norm(module: torch.nn.Module) -> torch.Tensor:
    device = next(module.parameters()).device
    sq = torch.tensor(0.0, device=device)
    for p in module.parameters():
        if p.grad is not None:
            sq = sq + p.grad.pow(2).sum()
    return sq.sqrt()


def _grad_norm_from_grads(grads, device=None) -> torch.Tensor:
    sq = None
    for g in grads:
        if g is None:
            continue
        term = g.pow(2).sum()
        sq = term if sq is None else sq + term
    if sq is None:
        return torch.tensor(0.0, device=device)
    return sq.sqrt()


def _grad_cos(grads_a, grads_b, device=None) -> torch.Tensor:
    dot = None
    for a, b in zip(grads_a, grads_b):
        if a is None or b is None:
            continue
        term = (a * b).sum()
        dot = term if dot is None else dot + term
    if dot is None:
        return torch.tensor(0.0, device=device)
    na = _grad_norm_from_grads(grads_a, device=device)
    nb = _grad_norm_from_grads(grads_b, device=device)
    return dot / (na * nb).clamp_min(1e-12)


def _log_encoder_loss_grad_ratio(
    self, stage, pred_loss, sigreg_loss, lambd, contrastive_loss=None
):
    """Log ||∇(λ L_sig)|| / ||∇ L_dyn|| on encoder params (and contrastive if present)."""
    if not hasattr(self.model, "encoder"):
        return
    enc_params = [p for p in self.model.encoder.parameters() if p.requires_grad]
    if not enc_params:
        return
    g_dyn = torch.autograd.grad(
        pred_loss, enc_params, retain_graph=True, allow_unused=True
    )
    g_sig = torch.autograd.grad(
        lambd * sigreg_loss, enc_params, retain_graph=True, allow_unused=True
    )
    device = pred_loss.device
    dyn_norm = _grad_norm_from_grads(g_dyn, device=device).detach()
    sig_norm = _grad_norm_from_grads(g_sig, device=device).detach()
    metrics = {
        "encoder_dyn_grad_norm": dyn_norm,
        "encoder_sigreg_grad_norm": sig_norm,
        "encoder_sigreg_dyn_grad_ratio": sig_norm / dyn_norm.clamp_min(1e-12),
        "encoder_pred_sigreg_grad_cos": _grad_cos(
            g_dyn, g_sig, device=device
        ).detach(),
    }
    if contrastive_loss is not None:
        g_nce = torch.autograd.grad(
            contrastive_loss, enc_params, retain_graph=True, allow_unused=True
        )
        nce_norm = _grad_norm_from_grads(g_nce, device=device).detach()
        metrics["encoder_contrastive_grad_norm"] = nce_norm
        metrics["encoder_contrastive_dyn_grad_ratio"] = (
            nce_norm / dyn_norm.clamp_min(1e-12)
        )
        metrics["encoder_pred_contrastive_grad_cos"] = _grad_cos(
            g_dyn, g_nce, device=device
        ).detach()
    _log_diag(self, stage, metrics)


def _log_pred_diagnostics(
    self,
    stage: str,
    pred: torch.Tensor,
    tgt: torch.Tensor,
    prefix: str = "pred",
):
    """Norms and per-slot loss for predictions.

    Supports slot preds (B, T, K, D) and emb preds (B, T, D).
    """
    err = pred - tgt
    metrics = {
        f"{prefix}_norm": pred.norm(dim=-1).mean().detach(),
        f"{prefix}_target_norm": tgt.norm(dim=-1).mean().detach(),
        f"{prefix}_error_norm": err.norm(dim=-1).mean().detach(),
    }
    if pred.ndim == 4:
        per_slot = err.pow(2).mean(dim=(0, 1, 3))
        for k, v in enumerate(per_slot):
            metrics[f"{prefix}_loss_slot_{k}"] = v.detach()
    _log_diag(self, stage, metrics)


class LeWMModule(spt.Module):
    def __init__(self, *args, cfg=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._cfg = cfg
        self._resume_epoch = 0

    def on_train_start(self):
        super().on_train_start()
        start = self._resume_epoch
        if not start:
            return
        trainer = self.trainer
        if start >= trainer.max_epochs:
            raise ValueError(
                f"ckpt epoch {start} >= trainer.max_epochs {trainer.max_epochs}; "
                "increase trainer.max_epochs"
            )
        trainer.fit_loop.epoch_progress.increment_by(start)
        n_batches = trainer.num_training_batches
        if n_batches == float("inf"):
            raise ValueError("Cannot resume: unknown num_training_batches (infinite dataloader)")
        steps = start * int(n_batches)
        trainer.fit_loop.epoch_loop.manual_optimization.optim_step_progress.increment_by(steps)
        # spt.Module steps every scheduler once per batch regardless of the
        # configured "interval", so `last_epoch` here is a step count, not an
        # epoch count.
        for sch_cfg in trainer.lr_scheduler_configs:
            sch = sch_cfg.scheduler
            sch.last_epoch = steps - 1
            sch.step()
        lrs = [f"{pg['lr']:.2e}" for pg in trainer.optimizers[0].param_groups]
        print(
            f"Resumed at epoch {start}/{trainer.max_epochs} "
            f"({steps} steps; scheduler last_epoch={steps}, lr={lrs})"
        )

    def configure_optimizers(self):
        result = super().configure_optimizers()
        # spt multi-opt sets frequencies by name but not index→name; wire them up
        if isinstance(self.optim, dict):
            for i, (name, cfg) in enumerate(self.optim.items()):
                if isinstance(cfg, dict) or OmegaConf.is_config(cfg):
                    if cfg.get("modules") is not None:
                        self._optimizer_index_to_name[i] = name
        return result

    def after_manual_backward(self):
        if not self._cfg.diagnostics.log_grad_norms:
            return
        stage = "fit"
        metrics = {}
        if hasattr(self.model, "predictor"):
            metrics["predictor_grad_norm"] = _grad_norm(self.model.predictor).detach()
        if hasattr(self.model, "encoder"):
            metrics["encoder_grad_norm"] = _grad_norm(self.model.encoder).detach()
        if metrics:
            _log_diag(self, stage, metrics)


def grad_route(x, a):
    """Forward value x; backward gradient scaled by a."""
    return x.detach() + a * (x - x.detach())


def lejepa_forward(self, batch, stage, cfg):
    """encode observations, predict next states, compute losses."""
    ctx_len = cfg.history_size
    n_preds = cfg.num_preds
    lambd = cfg.loss.sigreg.weight

    # Replace NaN values with 0 (occurs at sequence boundaries)
    batch["action"] = torch.nan_to_num(batch["action"], 0.0)

    slot_cfg = cfg.loss.slot
    contrastive_lambd = cfg.loss.contrastive.weight
    contrastive_coeff = _contrastive_coeff(
        contrastive_lambd,
        cfg.loss.contrastive.ramp,
        self.global_step,
        self.trainer.estimated_stepping_batches,
    )
    contrast_valid = self.model.encoder.spatial_encoder.contrast_valid if contrastive_lambd > 0 else None
    if contrast_valid is not None and not cfg.loss.contrastive.get("exclude_boundary", True):
        contrast_valid = torch.ones_like(contrast_valid)

    output = self.model.encode(batch, return_content=contrastive_lambd > 0)

    stats = compute_slot_stats(output["slots"], output["slot_masks"])
    _log_diag(self, stage, stats)

    emb = output["emb"]  # (B, T, D)
    ctx_act = output["act_emb"][:, :ctx_len]
    total = self.trainer.estimated_stepping_batches
    u = min(self.global_step / total, 1.0) if total != float("inf") else 1.0
    alpha, beta = slot_cfg.alpha, slot_cfg.beta
    state = output["slots"]

    pred_g = self.model.predict_global(emb[:, :ctx_len], ctx_act)
    output["global_loss"] = F.mse_loss(pred_g, emb[:, n_preds:])

    hist = grad_route(state[:, :ctx_len], alpha)
    tgt = grad_route(state[:, n_preds:], beta)
    pred = self.model.predict(hist, ctx_act)
    raw = F.mse_loss(pred, tgt)
    h = hist.detach().float()
    v_s = (h - h.mean(dim=(0, 1), keepdim=True)).square().mean()
    rel = raw / (v_s + slot_cfg.eps)
    output["pred_loss"] = rel if slot_cfg.type == "relative" else raw
    slot_w = slot_cfg.weight * min(1.0, u / slot_cfg.ramp)
    output["loss"] = cfg.loss.global_jepa.weight * output["global_loss"] + slot_w * output["pred_loss"]

    _log_diag(
        self,
        stage,
        {
            "slot_v": v_s.detach(),
            "slot_weight": torch.tensor(float(slot_w), device=raw.device),
        },
    )
    if cfg.diagnostics.enabled:
        _log_pred_diagnostics(self, stage, pred.detach(), tgt.detach(), prefix="pred")

    output["sigreg_loss"] = self.sigreg(emb.transpose(0, 1))  # SIGReg expects (T, B, D)
    output["loss"] = output["loss"] + lambd * output["sigreg_loss"]

    if cfg.diagnostics.enabled:
        _log_diag(self, stage, compute_slot_vector_stats(state))
    if contrastive_lambd > 0:
        output["contrastive_loss"], contrastive_diag = _contrastive(
            self,
            output["content_features"],
            output["slot_masks"],
            contrast_valid,
            cfg.loss.contrastive.temperature,
            contrastive_coeff,
        )
        output["loss"] = output["loss"] + contrastive_coeff * output["contrastive_loss"]
        _log_diag(self, stage, contrastive_diag)

    contrastive_term = contrastive_coeff * output["contrastive_loss"] if contrastive_lambd > 0 else None

    rgb_out = None
    if OmegaConf.select(cfg, "loss.rgb_recon.enabled", default=False):
        decoder = getattr(self.model, "rgb_decoder", None)
        if decoder is None:
            raise RuntimeError("loss.rgb_recon.enabled but model has no rgb_decoder")
        rgb_out = decode_rgb_reconstruction(decoder, output["slots"], batch["pixels"])
        output["rgb_loss"] = F.mse_loss(rgb_out["recon"], rgb_out["target"])
        output["loss"] = output["loss"] + cfg.loss.rgb_recon.weight * output["rgb_loss"]

    if stage == "fit" and cfg.diagnostics.enabled and cfg.diagnostics.log_grad_norms:
        _log_encoder_loss_grad_ratio(
            self,
            stage,
            output["pred_loss"],
            output["sigreg_loss"],
            lambd,
            contrastive_loss=contrastive_term,
        )

    losses_dict = {f"{stage}/{k}": v.detach() for k, v in output.items() if "loss" in k}
    self.log_dict(losses_dict, on_step=True, sync_dist=True)

    # validate: first batch only (batch_idx injected by spt.Module); fit: every N steps
    batch_idx = batch.get("batch_idx", 0)
    is_validate = stage == "validate"
    should_log_viz = (
        "slot_masks" in output
        and cfg.viz.slot_masks.enabled
        and self.trainer.is_global_zero
        and (
            (is_validate and batch_idx == 0)
            or (not is_validate and self.global_step % cfg.viz.slot_masks.interval == 0)
        )
    )
    if should_log_viz:
        stats = spt.data.dataset_stats.ImageNet
        pixels0 = batch["pixels"][0].detach()
        masks0 = output["slot_masks"][0].detach()
        grid = visualize_slot_attention(pixels0, masks0, stats["mean"], stats["std"])
        # uint8 so wandb does not guess a range: a float image with max > 1 (e.g. 1.0000001) is clipped to 0/1, i.e. black.
        image = (torch.nan_to_num(grid).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
        _log_wandb_images(self, {f"{stage}/slot_attention": image})

    rgb_viz_interval = OmegaConf.select(cfg, "viz.rgb_recon.interval", default=500)
    should_log_rgb_viz = (
        rgb_out is not None
        and self.trainer.is_global_zero
        and (
            (is_validate and batch_idx == 0)
            or (not is_validate and self.global_step % rgb_viz_interval == 0)
        )
    )
    if should_log_rgb_viz:
        grid = visualize_rgb_decoder(
            rgb_out["target"][0].detach(),
            rgb_out["recon"][0].detach().clamp(0, 1),
            rgb_out["rgbs"][0].detach().clamp(0, 1),
            rgb_out["masks"][0].detach(),
        )
        _log_wandb_images(self, {f"{stage}/rgb_reconstruction": grid.permute(1, 2, 0).numpy()})
    return output


def _attach_rgb_decoder(model, cfg):
    """Build a default slot RGB decoder when reconstruction loss is enabled."""
    if not OmegaConf.select(cfg, "loss.rgb_recon.enabled", default=False):
        return
    if getattr(model, "rgb_decoder", None) is not None:
        return
    rgb_cfg = cfg.loss.rgb_recon
    size = OmegaConf.select(cfg, "loss.rgb_recon.image_size", default=64)
    image_size = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    slot_dim = model.encoder.corrector.slot_dim
    decoder = SaviCnnDecoder(
        image_size=image_size,
        num_channels=list(rgb_cfg.get("num_channels", [64, 64, 64, 64])),
        kernel_sizes=list(rgb_cfg.get("kernel_sizes", [5, 5, 5, 5])),
        strides=list(rgb_cfg.get("strides", [1, 1, 1, 1])),
        in_channels=slot_dim,
    )
    model.rgb_decoder = decoder
    with open_dict(cfg):
        cfg.model.rgb_decoder = {
            "_target_": "golewm.savi.encoder.SaviCnnDecoder",
            "image_size": list(image_size),
            "num_channels": list(rgb_cfg.get("num_channels", [64, 64, 64, 64])),
            "kernel_sizes": list(rgb_cfg.get("kernel_sizes", [5, 5, 5, 5])),
            "strides": list(rgb_cfg.get("strides", [1, 1, 1, 1])),
            "in_channels": int(slot_dim),
        }


@hydra.main(version_base=None, config_path="./config/train", config_name="golewm")
def run(cfg):
    # Seed before anything draws random numbers: model init, SIGReg projections, dropout, DataLoader workers.
    pl.seed_everything(cfg.seed, workers=True)

    #########################
    ##       dataset       ##
    #########################

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]
    
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

        cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    devices = cfg.trainer.devices
    if devices == "auto":
        n_devices = max(torch.cuda.device_count(), 1) if cfg.trainer.accelerator == "gpu" else 1
    elif isinstance(devices, int):
        n_devices = max(devices, 1)
    else:
        n_devices = max(len(devices), 1)
    if n_devices > 1:
        raise RuntimeError(
            f"SIGReg is single-GPU only; got {n_devices} devices. Set trainer.devices=1."
        )
    global_bs = cfg.loader.batch_size
    assert global_bs % n_devices == 0, (
        f"loader.batch_size ({global_bs}) must be divisible by device count ({n_devices})"
    )
    per_rank_bs = global_bs // n_devices
    loader_kwargs = {**OmegaConf.to_container(cfg.loader, resolve=True), "batch_size": per_rank_bs}

    train = torch.utils.data.DataLoader(
        train_set, **loader_kwargs, shuffle=True, drop_last=True, generator=rnd_gen
    )
    val = torch.utils.data.DataLoader(
        val_set, **loader_kwargs, shuffle=False, drop_last=False
    )
    
    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)
    _attach_rgb_decoder(world_model, cfg)
    speed = cfg.get("speed", {})
    if speed.get("channels_last") or speed.get("compile_encoder"):
        spatial = getattr(getattr(world_model, "encoder", None), "spatial_encoder", None)
        if hasattr(spatial, "enable_speedups"):
            spatial.enable_speedups(
                channels_last=bool(speed.get("channels_last")), compile=bool(speed.get("compile_encoder"))
            )
    if n_devices > 1:
        world_model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(world_model)

    opt_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
    encoder_lr = opt_cfg.pop("encoder_lr", None)
    # Split LR: slot encoder only vs everything else.
    # encoder_opt must be listed first so its regex wins over the catch-all `model`.
    if encoder_lr is not None:
        optimizers = {
            "encoder_opt": {
                "modules": r"model\.encoder",
                "optimizer": {**opt_cfg, "lr": encoder_lr},
                "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
                "interval": "epoch",
            },
            "dynamics_opt": {
                "modules": r"model",
                "optimizer": dict(opt_cfg),
                "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
                "interval": "epoch",
            },
        }
    else:
        optimizers = {
            "model_opt": {
                "modules": r"model",
                "optimizer": dict(opt_cfg),
                "scheduler": {"type": "LinearWarmupCosineAnnealingLR"},
                "interval": "epoch",
            },
        }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = LeWMModule(
        model = world_model,
        sigreg = _make_sigreg(cfg),
        forward=partial(lejepa_forward, cfg=cfg),
        optim=optimizers,
        cfg=cfg,
    )

    ##########################
    ##       training       ##
    ##########################

    run_name = cfg.run_name
    run_dir = Path(swm.data.utils.get_cache_dir(sub_folder='checkpoints'), run_name)

    logger = None
    if cfg.wandb.enabled:
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))

    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)

    object_dump_callback = SaveCkptCallback(
        run_name=run_name, cfg=cfg.model, epoch_interval=1,
    )

    trainer = pl.Trainer(
        **cfg.trainer,
        callbacks=[object_dump_callback],
        num_sanity_val_steps=1,
        logger=logger,
        enable_checkpointing=True,
    )

    if cfg.ckpt_path:
        ckpt = Path(cfg.ckpt_path).expanduser()
        if not ckpt.is_absolute():
            ckpt = Path(hydra.utils.get_original_cwd()) / ckpt
        ckpt = ckpt.resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"ckpt_path not found: {ckpt}")
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        if any(k.startswith("model.") for k in sd):
            sd = {
                k[len("model.") :] if k.startswith("model.") else k: v
                for k, v in sd.items()
            }
        sd.pop("mask_token", None)
        world_model.model.load_state_dict(sd, strict=True)
        epoch = cfg.ckpt_epoch
        if epoch is None:
            m = re.search(r"weights_epoch_(\d+)\.pt$", ckpt.name)
            if m is None:
                raise ValueError(
                    f"Cannot infer epoch from {ckpt.name}; pass ckpt_epoch="
                )
            epoch = int(m.group(1))
        world_model._resume_epoch = int(epoch)
        print(f"Loaded weights from {ckpt} (resume epoch {world_model._resume_epoch})")

    # spt's RegistryLogger writes metrics.csv under ~/.cache (CephFS here); a transient
    # BlockingIOError on that flush must not kill the run.
    from stable_pretraining.registry.logger import RegistryLogger

    harden_logger_save(RegistryLogger)

    manager = spt.Manager(
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=cfg.seed,
    )

    manager()
    return


if __name__ == "__main__":
    run()
