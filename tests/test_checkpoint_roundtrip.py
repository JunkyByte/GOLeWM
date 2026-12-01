"""A model saved by training (save_pretrained) loads back with swm's load_pretrained.

Checkpoints store every Hydra `_target_` path, so moving or renaming a class breaks them.
"""
from pathlib import Path

import hydra
import stable_worldmodel as swm
import torch

CONFIG_DIR = str(Path(__file__).resolve().parents[1] / "config" / "train")


def test_saved_checkpoint_loads_with_load_pretrained(tmp_path):
    with hydra.initialize_config_dir(version_base=None, config_dir=CONFIG_DIR):
        cfg = hydra.compose(config_name="golewm", overrides=["img_size=64", "model.action_encoder.input_dim=4"])
    model = hydra.utils.instantiate(cfg.model)
    swm.wm.utils.save_pretrained(model, run_name="run", config=cfg.model, filename="weights_epoch_1.pt", cache_dir=str(tmp_path))

    loaded = swm.wm.utils.load_pretrained("run/weights_epoch_1.pt", cache_dir=str(tmp_path))

    assert type(loaded) is type(model)
    for (k, a), (_, b) in zip(model.state_dict().items(), loaded.state_dict().items()):
        assert torch.equal(a, b), k
