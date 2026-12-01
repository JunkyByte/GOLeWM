# Shared by submit.sh, submit_train.sh and final_eval.sh. Each script starts with
#   source "$(dirname "${BASH_SOURCE[0]}")/jobs.sh" "$@"; set -- "${JOB_ARGS[@]}"
# and runs each job with
#   run_job <name> <time> <cpus> <mem> <<EOF
#   ...bash lines...
#   EOF
#
# A job runs here, blocking (python in this shell), unless --slurm is passed: then it is
# submitted with sbatch. --local forces a direct run. Without either flag, JOBS_MODE decides
# (environment, else jobs.local.sh). Scripts called by other scripts inherit the mode.
#
# Settings (paths, environment setup, slurm account/partition) come from jobs.local.sh, which
# git ignores. Create it with: cp jobs.example.sh jobs.local.sh

JOBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${JOBS_DIR}/jobs.local.sh" ]]; then
  source "${JOBS_DIR}/jobs.local.sh"
else
  echo "jobs.sh: no jobs.local.sh, using jobs.example.sh (cp jobs.example.sh jobs.local.sh to edit)" >&2
  source "${JOBS_DIR}/jobs.example.sh"
fi

JOB_ARGS=()
for _arg in "$@"; do
  case "${_arg}" in
    --slurm) JOBS_MODE=slurm ;;
    --local) JOBS_MODE=local ;;
    *) JOB_ARGS+=("${_arg}") ;;
  esac
done
unset _arg

case "${JOBS_MODE:-local}" in
  local|slurm) ;;
  *) echo "jobs.sh: JOBS_MODE=${JOBS_MODE} (use local or slurm)" >&2; exit 1 ;;
esac
export JOBS_MODE="${JOBS_MODE:-local}"
export STABLEWM_HOME CACHE_DIR

# run_job <name> <time> <cpus> <mem>; the job's bash lines come on stdin.
run_job() {
  local name="${1:0:64}" time="$2" cpus="$3" mem="$4" body
  body="$(cat)"
  if [[ "${JOBS_MODE}" == slurm ]]; then
    local args=(-N 1 -n 1 --time="${time}" --cpus-per-task="${cpus}" --mem="${mem}"
                -J "${name}" -o "${LOG_DIR}/%j.job" -e "${LOG_DIR}/%j.job")
    [[ -n "${SLURM_ACCOUNT:-}" ]] && args+=(-A "${SLURM_ACCOUNT}")
    [[ -n "${SLURM_PARTITION:-}" ]] && args+=(-p "${SLURM_PARTITION}")
    [[ -n "${SLURM_GRES:-}" ]] && args+=(--gres="${SLURM_GRES}")
    mkdir -p "${LOG_DIR}"
    sbatch "${args[@]}" ${SLURM_EXTRA_ARGS[@]+"${SLURM_EXTRA_ARGS[@]}"} <<EOF
#!/bin/bash
set -euo pipefail
${SLURM_SETUP:-}
${body}
EOF
  else
    echo "jobs.sh: running ${name} here (pass --slurm to submit it)" >&2
    SLURM_JOB_ID=local bash -c "set -euo pipefail
${LOCAL_SETUP:-}
${body}"
  fi
}

# latest_ckpt <run-or-ckpt>: a .pt path is printed as is; a run name prints
# <run>/weights_epoch_<last>.pt (predictor_epoch_<last>.pt when there are no weights).
latest_ckpt() {
  local run="${1%/}" dir prefix f e last=-1
  if [[ "${run}" == *.pt ]]; then
    echo "${run}"
    return
  fi
  dir="${STABLEWM_HOME%/}/checkpoints/${run}"
  if [[ ! -d "${dir}" ]]; then
    echo "checkpoint dir not found: ${dir}" >&2
    return 1
  fi
  for prefix in weights_epoch_ predictor_epoch_; do
    for f in "${dir}/${prefix}"*.pt; do
      e="$(basename "${f}" .pt)"
      e="${e#"${prefix}"}"
      [[ "${e}" =~ ^[0-9]+$ ]] && (( e > last )) && last="${e}"
    done
    if (( last >= 0 )); then
      echo "${run}/${prefix}${last}.pt"
      return
    fi
  done
  echo "no weights_epoch_*.pt or predictor_epoch_*.pt in ${dir}" >&2
  return 1
}
