import os

os.environ["MUJOCO_GL"] = "egl"

import json
import re
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf, open_dict
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms
import stable_worldmodel as swm


EPOCH_RE = re.compile(r"weights_epoch_(\d+)\.pt")
_USE_GLOBAL_PREDICTOR = False


def _pop_global_flag(argv):
    flag = "--use-global-predictor"
    if flag not in argv:
        return False
    argv[:] = [a for a in argv if a != flag]
    return True


def with_global_model(path: Path, model_name: str) -> Path:
    """Point a result path at `<model_name>_global` so it does not collide."""
    tagged = f"{model_name}_global"
    parts = list(path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == model_name:
            parts[i] = tagged
            return Path(*parts)
    if path.suffix:
        return path.with_name(f"{path.stem}_global{path.suffix}")
    return path.parent / tagged


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def img_transform(cfg):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"

    episode_idx = dataset.get_col_data(col_name)
    step_idx = dataset.get_col_data("step_idx")
    lengths = []
    for ep_id in episodes:
        lengths.append(np.max(step_idx[episode_idx == ep_id]) + 1)
    return np.array(lengths)


def get_dataset(cfg, dataset_name):
    dataset_path = Path(cfg.cache_dir or swm.data.utils.get_cache_dir())
    dataset = swm.data.HDF5Dataset(
        dataset_name,
        keys_to_cache=cfg.dataset.keys_to_cache,
        cache_dir=dataset_path,
    )
    return dataset


@hydra.main(version_base=None, config_path="./config/eval", config_name="pusht")
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget
    ), "Planning horizon must be smaller than or equal to eval_budget"

    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    image_shape = (
        int(cfg.world.get("height", 224)),
        int(cfg.world.get("width", 224)),
    )
    world = swm.World(**cfg.world, image_shape=image_shape)

    # create the transform
    transform = {
        "pixels": img_transform(cfg),
        "goal": img_transform(cfg),
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(stats_dataset.get_col_data(col_name), return_index=True)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ["pixels"]:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- run evaluation
    policy = cfg.get("policy", "random")
    use_global = bool(
        _USE_GLOBAL_PREDICTOR
        or OmegaConf.select(cfg, "use_global_predictor", default=False)
    )
    model_name = Path(str(cfg.policy)).parent.name

    cost_ignore_slot = OmegaConf.select(cfg, "cost_ignore_slot", default=None)
    if cost_ignore_slot is not None:
        cost_ignore_slot = OmegaConf.to_container(cost_ignore_slot)

    if policy != "random":
        model = swm.wm.utils.load_pretrained(cfg.policy)
        if use_global:
            model.plan_with_global = True
            print(f"planning with global predictor; results tagged {model_name}_global")
        if cost_ignore_slot is not None:
            if use_global:
                raise SystemExit("cost_ignore_slot is only for slot-cost planning")
            model.cost_ignore_slot = cost_ignore_slot
            print(f"goal cost ignores slots {list(cost_ignore_slot)}")
        model = model.to("cuda")
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        config = swm.PlanConfig(**cfg.plan_config)
        solver = hydra.utils.instantiate(cfg.solver, model=model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=config, process=process, transform=transform
        )

    else:
        if use_global:
            raise SystemExit("--use-global-predictor requires a GOLeWM checkpoint")
        if cost_ignore_slot is not None:
            raise SystemExit("cost_ignore_slot is only for slot-cost planning")
        policy = swm.policy.RandomPolicy()

    if use_global:
        with open_dict(cfg):
            cfg.use_global_predictor = True

    results_path = (
        Path(swm.data.utils.get_cache_dir(), cfg.policy).parent
        if cfg.policy != "random"
        else Path(__file__).parent
    )
    if use_global:
        results_path = with_global_model(results_path, model_name)

    # sample the episodes and the starting indices
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    # Map each dataset row’s episode_idx to its max_start_idx
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    max_start_per_row = np.array(
        [max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)]
    )

    # remove all the lines of dataset for which dataset['step_idx'] > max_start_per_row
    valid_mask = dataset.get_col_data("step_idx") <= max_start_per_row
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), "valid starting points found for evaluation.")

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False
    )

    # sort increasingly to avoid issues with HDF5Dataset indexing
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    eval_episodes = dataset.get_row_data(random_episode_indices)[col_name]
    eval_start_idx = dataset.get_row_data(random_episode_indices)["step_idx"]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
    )
    end_time = time.time()

    print(metrics)

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("a") as f:
        f.write("\n")  # separate from previous runs

        f.write("==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n")

        f.write("==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")

    json_path = OmegaConf.select(cfg, "output.json_path", default=None)
    if json_path:
        policy_str = str(cfg.policy)
        epoch_m = EPOCH_RE.search(policy_str)
        config_name = HydraConfig.get().job.config_name
        exp_name = Path(policy_str).parent.name if policy_str != "random" else "random"
        if use_global and exp_name != "random":
            exp_name = f"{exp_name}_global"
        payload = {
            "exp": exp_name,
            "config": config_name,
            "policy": policy_str,
            "epoch": int(epoch_m.group(1)) if epoch_m else None,
            "seed": int(cfg.seed),
            "num_eval": int(cfg.eval.num_eval),
            "img_size": int(cfg.eval.img_size),
            "cost_ignore_slot": None if cost_ignore_slot is None else list(cost_ignore_slot),
            "metrics": _jsonable(metrics),
            "eval_time": float(end_time - start_time),
        }
        out = Path(json_path)
        if not out.is_absolute():
            out = Path(hydra.utils.get_original_cwd()) / out
        if use_global:
            out = with_global_model(out, model_name)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    _USE_GLOBAL_PREDICTOR = _pop_global_flag(sys.argv)
    run()
