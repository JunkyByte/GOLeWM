"""Load trained GOLeWM checkpoints: weights path, model config.json, training config.yaml."""

import json
from pathlib import Path

import hydra
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf, open_dict


def resolve_weights(policy: str) -> Path:
    p = Path(policy).expanduser()
    if p.is_file():
        return p.resolve()
    cache = Path(swm.data.utils.get_cache_dir())
    ckpts = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints"))
    for cand in (ckpts / policy, cache / policy, Path(policy)):
        if cand.is_file():
            return cand.resolve()
    raise SystemExit(f"checkpoint not found: {policy}")


def load_train_yaml(ckpt_dir: Path) -> dict:
    yaml_path = ckpt_dir / "config.yaml"
    if not yaml_path.is_file():
        return {}
    return OmegaConf.to_container(OmegaConf.load(yaml_path), resolve=False) or {}


def load_model_cfg(cfg_json: Path):
    raw = json.loads(cfg_json.read_text())
    if isinstance(raw, dict) and "model" in raw and isinstance(raw["model"], dict):
        return raw["model"]
    if isinstance(raw, dict) and "_target_" in raw:
        return raw
    raise SystemExit(f"Unrecognized config.json schema at {cfg_json}")


def instantiate_frozen(model_cfg: dict, weights: Path, device: torch.device):
    cfg = OmegaConf.create(model_cfg)
    if OmegaConf.select(cfg, "action_encoder.input_dim") in (None, "???"):
        with open_dict(cfg):
            cfg.action_encoder.input_dim = 1
    model = hydra.utils.instantiate(cfg)
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    if any(k.startswith("model.") for k in sd):
        sd = {k[len("model.") :] if k.startswith("model.") else k: v for k, v in sd.items()}
    model.load_state_dict(sd, strict=False)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model, set(sd)
