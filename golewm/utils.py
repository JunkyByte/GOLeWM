import numpy as np
import torch
from stable_pretraining import data as dt
from lightning.pytorch.callbacks import Callback

def infer_img_size(model_cfg, train_cfg=None, override=None) -> int:
    """Input resolution the checkpoint encoder was built for.

    ``config.json`` stores the resolved ``image_size`` (positional grid).
    Top-level ``config.yaml`` ``img_size`` is only a fallback: a model-level
    override can disagree with it, and eval configs default to 192.
    """
    if override is not None:
        return int(override)
    for path in (
        ("encoder", "spatial_encoder", "image_size"),
        ("encoder", "image_size"),
        ("spatial_encoder", "image_size"),
    ):
        cur = model_cfg
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                cur = None
                break
            cur = cur[key]
        if isinstance(cur, (list, tuple)):
            cur = cur[0] if cur else None
        if isinstance(cur, int) and not isinstance(cur, bool):
            return cur
        if isinstance(cur, str) and cur.isdigit():
            return int(cur)
    raw = train_cfg.get("img_size") if isinstance(train_cfg, dict) else None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    return 192


def get_img_preprocessor(source: str, target: str, img_size: int = 192):
    imagenet_stats = dt.dataset_stats.ImageNet
    to_image = dt.transforms.ToImage(**imagenet_stats, source=source, target=target)
    resize = dt.transforms.Resize(img_size, source=source, target=target)
    return dt.transforms.Compose(to_image, resize)


class ZScoreNormalizer:
    """Picklable z-score normalizer — uses a class instead of a closure so it
    survives pickle when DataLoader workers are spawned (required by LanceDataset)."""

    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, x):
        return ((x - self.mean) / self.std).float()


def get_column_normalizer(dataset, source: str, target: str):
    """Get normalizer for a specific column in the dataset."""
    col_data = dataset.get_col_data(source)
    data = torch.from_numpy(np.array(col_data))
    data = data[~torch.isnan(data).any(dim=1)]
    mean = data.mean(0, keepdim=True).clone()
    std = data.std(0, keepdim=True).clone()
    return dt.transforms.WrapTorchTransform(ZScoreNormalizer(mean, std), source=source, target=target)

class SaveCkptCallback(Callback):
    """Callback to save model checkpoint after each epoch using save_pretrained."""

    def __init__(self, run_name, cfg, epoch_interval: int = 1):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)

        if trainer.is_global_zero:
            if (trainer.current_epoch + 1) % self.epoch_interval == 0:
                self._save(pl_module.model, trainer.current_epoch + 1)

            if (trainer.current_epoch + 1) == trainer.max_epochs:
                self._save(pl_module.model, trainer.current_epoch + 1)

    def _save(self, model, epoch):
        from stable_worldmodel.wm.utils import save_pretrained
        save_pretrained(
            model,
            run_name=self.run_name,
            config=self.cfg,
            filename=f'weights_epoch_{epoch}.pt',
        )

def _trim_partial_line(path) -> None:
    """Drop a trailing incomplete line left by an interrupted append (or the file, if that is all)."""
    import os

    try:
        with open(path, "rb+") as f:
            size = f.seek(0, os.SEEK_END)
            if size == 0:
                return
            f.seek(size - 1)
            if f.read(1) == b"\n":
                return
            chunk = min(size, 1 << 20)
            f.seek(size - chunk)
            cut = f.read(chunk).rfind(b"\n")
            if cut >= 0:
                f.truncate(size - chunk + cut + 1)
                return
        if chunk == size:
            os.remove(path)  # only a partial header: let the writer recreate it with a header
    except OSError:
        pass


def harden_logger_save(cls, retries: int = 5, delay: float = 2.0):
    """Make ``cls.save`` survive transient filesystem errors instead of killing the run.

    On CephFS a metrics flush can fail with ``BlockingIOError: [Errno 11]`` under load. Each failed
    attempt trims a partial trailing CSV line, waits, and retries. After ``retries`` failures the
    flush is skipped with a warning: unwritten rows stay buffered and go out with the next flush.
    A retried append can repeat rows that were already written; they carry the same step and values.
    """
    import functools
    import sys
    import time

    orig = cls.save
    if getattr(orig, "_hardened", False):
        return cls

    @functools.wraps(orig)
    def save(self):
        for attempt in range(1, retries + 1):
            try:
                return orig(self)
            except OSError as err:
                writer = getattr(self, "_experiment", None)
                path = getattr(writer, "metrics_file_path", None)
                if path:
                    _trim_partial_line(path)
                if attempt == retries:
                    print(
                        f"[metrics] {cls.__name__}.save failed {retries}x ({err!r}); "
                        "skipping this flush, rows stay buffered",
                        file=sys.stderr,
                        flush=True,
                    )
                    return None
                time.sleep(delay * attempt)

    save._hardened = True
    cls.save = save
    return cls


def to_hwc(im: np.ndarray) -> np.ndarray:
    if im.ndim == 3 and im.shape[0] in (1, 3) and im.shape[0] < im.shape[-1]:
        return np.transpose(im, (1, 2, 0))
    return im
