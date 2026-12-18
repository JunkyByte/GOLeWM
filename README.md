# GOLeWM
### Learning Object-Centric World Models with Joint Global and Slot Prediction

Adriano Donninelli, Emanuele Panizon (AREA Science Park)

**Abstract:** Joint-Embedding predictive architectures (JEPAs) provide an efficient framework for learning world models by predicting how latent representations change in response to actions. In many such models, the learned representation summarizes the scene, leaving individual entities and interactions implicit. Object-centric encoders make individual objects explicit, but often rely on image or feature reconstruction during training. In this work, we introduce GOLeWM (Global and Object-centric LeWorldModel), a framework that jointly learns object-centric representations and their action-conditioned dynamics from pixels without reconstruction or pretraining. GOLeWM trains a shared object-centric encoder with two predictive branches. The global branch aggregates object representations into a scene embedding and predicts how it changes, with SIGReg discouraging collapse. The object-level branch predicts how entities evolve, allowing planning directly in object space. We benchmark GOLeWM on four visual-control environments, achieving a mean success rate of 93.2%, exceeding the averages for LeWorldModel (79.8%), Sub-JEPA (86.1%), and DINO-WM (84.8%).

<p align="center">
   <b>[ <a href="https://arxiv.org/abs/2611.41536">Paper</a> | <a href="https://huggingface.co/JunkyByte/GOLeWM">Checkpoints</a> ]</b>
</p>

If you find this code useful, please cite:
```
@article{donninelli2026golewm,
  title={GOLeWM: Learning Object-Centric World Models with Joint Global and Slot Prediction},
  author={Donninelli, Adriano and Panizon, Emanuele},
  journal={arXiv preprint arXiv:2611.41536},
  year={2026}
}
```

## Using the code
This codebase builds on [stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) for environment management, planning, and evaluation, and [stable-pretraining](https://github.com/galilai-group/stable-pretraining) for training.

**Installation** (Python 3.12, with [uv](https://docs.astral.sh/uv/)):
```bash
pip install uv   # if uv is not installed yet
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

`requirements.txt` pins the versions the paper experiments ran with. Run the scripts and `pytest`
from the repository root (the `golewm` package is imported from there, nothing is installed).

## Data

The four datasets are the LeWM ones: PushT, OGBench Cube, TwoRoom and Reacher. Datasets use the
HDF5 format. Download them from [HuggingFace](https://huggingface.co/collections/quentinll/lewm)
and decompress with:

```bash
tar --zstd -xvf archive.tar.zst
```

Place the extracted `.h5` files under `$STABLEWM_HOME/datasets/` (`$STABLEWM_HOME` defaults to `~/.stable_worldmodel`):
```bash
export STABLEWM_HOME=/path/to/your/storage
```

| Dataset | Data config | Eval config | File under `$STABLEWM_HOME/datasets` |
|---|---|---|---|
| PushT | `pusht` | `pusht` | `pusht_expert_train.h5` |
| OGBench Cube | `ogb` | `cube` | `ogbench/cube_single_expert.h5` |
| TwoRoom | `tworoom` | `tworoom` | `tworoom.h5` |
| Reacher | `dmc` | `reacher` | `reacher.h5` |

## Running jobs

Three scripts launch every job in the paper. Each runs its jobs here with python and waits for
them; add `--slurm` to submit them with sbatch instead.

| Script | Runs |
|---|---|
| `submit_train.sh [train.py args]` | training |
| `final_eval.sh <run> <eval config> [--use-global-predictor]` | planning eval of a run's last checkpoint, one job per eval seed |
| `submit.sh <tool> <run> [<run> ...] [args]` | analysis tools: `probe` (linear probes, latent rank) and `viz_slot_runs` (slot masks) |

Paths, the Python environment to activate in a job and slurm settings live in `jobs.local.sh`,
which git ignores:

```bash
cp jobs.example.sh jobs.local.sh   # then edit it
```

## Training

`golewm/model.py` contains the GOLeWM model. Training is configured with [Hydra](https://hydra.cc/)
under `config/train/`: `golewm.yaml` is the model, `oc-rgb.yaml` the RGB reconstruction baseline
(OC-RGB).

Training logs to [WandB](https://wandb.ai). Before the first run, set your WandB `entity` in
`config/train/launcher/local.yaml` (the default `project` is `golewm`), or disable logging with
`wandb.enabled=False`:
```yaml
wandb:
  config:
    entity: your_entity
    project: golewm
```

Run names follow `{GOLeWM|OC-RGB}-{pusht|ogb|tworoom|reacher}-{N}slots[-{tag}]-s{seed}`:

```bash
bash submit_train.sh data=pusht model.encoder.corrector.num_slots=4 seed=3072 run_name=GOLeWM-pusht-4slots-s3072
bash submit_train.sh --config-name oc-rgb data=pusht model.encoder.corrector.num_slots=4 seed=3072 run_name=OC-RGB-pusht-4slots-s3072
```

Each epoch writes `$STABLEWM_HOME/checkpoints/<run_name>/weights_epoch_<N>.pt` next to the
model `config.json`.

## Planning

Evaluation configs live under `config/eval/`. `final_eval.sh` plans with the last checkpoint of a
run over 6 evaluation seeds and writes `outputs/results/final/<run>/<env>/seed_*.json`:

```bash
bash final_eval.sh GOLeWM-pusht-4slots-s3072 pusht --img-size 192
bash final_eval.sh GOLeWM-pusht-4slots-s3072 pusht --img-size 192 --use-global-predictor
```

`--use-global-predictor` plans with the global predictor instead of the slot predictor. One eval
directly: `python eval.py --config-name=pusht policy=GOLeWM-pusht-4slots-s3072/weights_epoch_10.pt`.

## Reproducing the paper

Every run is named `{model}-{dataset}-{N}slots[-{tag}]-s{seed}`, which is how `print_analysis.py`
finds its results (`submit_train.sh` warns when `run_name` does not match):

- `model`: `GOLeWM` (config `golewm`) or `OC-RGB` (config `oc-rgb`, the RGB reconstruction baseline).
- `dataset`: `pusht`, `ogb`, `tworoom` or `reacher`; `tag` is optional, for ablations.

| Dataset | Data config | Eval config | Slots |
|---|---|---|---|
| `pusht` | `pusht` | `pusht` | 4 |
| `ogb` | `ogb` | `cube` | 4 |
| `tworoom` | `tworoom` | `tworoom` | 2 |
| `reacher` | `dmc` | `reacher` | 2 |

### Main results and OC-RGB baseline

GOLeWM and OC-RGB on the four datasets, 3 seeds each. The recipe for PushT is below; for the other
datasets substitute the dataset name, data config, eval config and slot count from the table above.

```bash
# 1. Train GOLeWM and OC-RGB
for s in 3072 3073 3074; do
  bash submit_train.sh                      data=pusht model.encoder.corrector.num_slots=4 seed=$s run_name=GOLeWM-pusht-4slots-s$s
  bash submit_train.sh --config-name oc-rgb data=pusht model.encoder.corrector.num_slots=4 seed=$s run_name=OC-RGB-pusht-4slots-s$s
done

# 2. Plan; GOLeWM is evaluated with both the slot and the global predictor
for s in 3072 3073 3074; do
  bash final_eval.sh GOLeWM-pusht-4slots-s$s pusht --img-size 192
  bash final_eval.sh GOLeWM-pusht-4slots-s$s pusht --img-size 192 --use-global-predictor
  bash final_eval.sh OC-RGB-pusht-4slots-s$s pusht --img-size 192
done

# 3. Linear probes, latent rank and slot masks
bash submit.sh probe {GOLeWM,OC-RGB}-pusht-4slots-s{3072,3073,3074}
bash submit.sh viz_slot_runs GOLeWM-pusht-4slots-s{3072,3073,3074}
```

With `--slurm`, wait for the training jobs to finish before steps 2 and 3. Outputs:
`outputs/results/final/<run>/` (slot predictor) and `outputs/results/final/<run>_global/` (global
predictor), `outputs/probe/<run>/`, `outputs/slot_runs/`.

### PushT ablations

Each removes one component from `GOLeWM-pusht-4slots`, trained with seed 3074:

| Tag | Change |
|---|---|
| `noct` | no contrastive loss (`loss.contrastive.weight=0`) |
| `noglobal` | no global predictor (`loss.global_jepa.weight=0`) |
| `nosigreg` | no SIGReg (`loss.sigreg.weight=0`) |
| `alpha0` | no gradient into history slots (`loss.slot.alpha=0`) |
| `detached-noglobal`, `detached-nosigreg` | the two above, plus `loss.slot.alpha=0` |

```bash
P="data=pusht model.encoder.corrector.num_slots=4 seed=3074"
R=GOLeWM-pusht-4slots
bash submit_train.sh $P run_name=$R-noct-s3074              loss.contrastive.weight=0
bash submit_train.sh $P run_name=$R-noglobal-s3074          loss.global_jepa.weight=0
bash submit_train.sh $P run_name=$R-nosigreg-s3074          loss.sigreg.weight=0
bash submit_train.sh $P run_name=$R-alpha0-s3074            loss.slot.alpha=0
bash submit_train.sh $P run_name=$R-detached-noglobal-s3074 loss.slot.alpha=0 loss.global_jepa.weight=0
bash submit_train.sh $P run_name=$R-detached-nosigreg-s3074 loss.slot.alpha=0 loss.sigreg.weight=0

ABLATIONS=($R-{noct,noglobal,nosigreg,alpha0,detached-noglobal,detached-nosigreg}-s3074)
for run in "${ABLATIONS[@]}"; do bash final_eval.sh $run pusht --img-size 192; done
bash submit.sh probe "${ABLATIONS[@]}"
```

### Tables

`print_analysis.py` prints the planning success (slot predictor, then global predictor), the
linear-probe Pearson r and the latent rank, and lists anything missing (eval seeds, `_global`
evals, probes) at the end:

```bash
python print_analysis.py GOLeWM-pusht-4slots-s{3072,3073,3074}     # one experiment, one row per seed
python print_analysis.py GOLeWM-{pusht,ogb,tworoom,reacher} OC-RGB-{pusht,ogb,tworoom,reacher}
python print_analysis.py GOLeWM-pusht-4slots GOLeWM-pusht-4slots-{noct,noglobal,detached-noglobal,nosigreg,detached-nosigreg,alpha0}
```

## Pretrained checkpoints

The 26 GOLeWM runs of the paper (main results and ablations) are on Hugging Face at
[JunkyByte/GOLeWM](https://huggingface.co/JunkyByte/GOLeWM). Each run is a folder with `config.json`,
`config.yaml` and `weights_epoch_10.pt`. Download one run (drop `--include` for all of them) into
`$STABLEWM_HOME/checkpoints/` and load it:

```bash
hf download JunkyByte/GOLeWM --include "checkpoints/GOLeWM-pusht-4slots-s3072/*" --local-dir $STABLEWM_HOME
```

```python
import stable_worldmodel as swm
model = swm.wm.utils.load_pretrained("GOLeWM-pusht-4slots-s3072/weights_epoch_10.pt")
```

## Repository layout

| Path | Contents |
|---|---|
| `golewm/` | the `golewm` package: model (`model.py`), predictors and SIGReg (`module.py`), slot attention (`savi/`), helpers |
| `train.py`, `eval.py` | training and planning eval |
| `probe.py`, `print_analysis.py` | linear probes and latent rank; paper tables |
| `viz_slot_runs.py` | slot masks across seeds |

## Acknowledgements

This repository is a fork of [LeWorldModel](https://github.com/lucas-maes/le-wm) (LeWM) by Lucas
Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun and Randall Balestriero, and uses their datasets
and evaluation setup. If you use it, please also cite LeWM:

```
@article{maes_lelidec2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint},
  year={2026}
}
```

The slot-attention encoder, slot initializers, OCVP-style slot predictor, slot aggregation
transformer, positional encoding and slot visualizations in `golewm/savi/` are adapted from the
code of [SOLD](https://github.com/maltemosbach/sold) by Malte Mosbach, Jan Niklas Ewertz, Angel
Villar-Corrales and Sven Behnke:

```
@inproceedings{sold2025mosbach,
  title={SOLD: Slot Object-Centric Latent Dynamics Models for Relational Manipulation Learning from Pixels},
  author={Mosbach, Malte and Ewertz, Jan Niklas and Villar-Corrales, Angel and Behnke, Sven},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2025}
}
```

## License

MIT, see [LICENSE](LICENSE). The LeWM code keeps its original copyright notice.
