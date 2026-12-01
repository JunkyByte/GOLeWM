# Settings for the job scripts (submit.sh, submit_train.sh, final_eval.sh), read by jobs.sh.
# Template: copy it to jobs.local.sh (ignored by git) and edit that copy.

# Where jobs run when no flag is given: local (python here, blocking) or slurm (sbatch).
# --slurm / --local on any script override it for that call.
JOBS_MODE="${JOBS_MODE:-local}"

# Checkpoints live in $STABLEWM_HOME/checkpoints; datasets are read from CACHE_DIR.
STABLEWM_HOME="${STABLEWM_HOME:-${HOME}/.stable_worldmodel}"
CACHE_DIR="${CACHE_DIR:-${STABLEWM_HOME}}"

# Bash lines run before every job, e.g. to activate the Python environment.
LOCAL_SETUP=''
SLURM_SETUP='source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate stable-worldmodel'

# Slurm. Empty values are not passed to sbatch.
SLURM_ACCOUNT=""
SLURM_PARTITION=""
SLURM_GRES="gpu:1"
SLURM_EXTRA_ARGS=()          # e.g. (--nodelist=node001 --qos=normal)
LOG_DIR="${JOBS_DIR}/logs/slurm"
