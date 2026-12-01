#!/bin/bash
# Usage: bash submit.sh <tool> <run-or-ckpt> [<run-or-ckpt> ...] [tool args...] [--slurm|--local]
# Runs one job per run with `python <tool script> --policy <ckpt> --cache-dir $CACHE_DIR [tool args]`.
# A run name uses the last weights_epoch_*.pt in its checkpoint dir (predictor_epoch_*.pt if there
# are none); a .pt path is used as is. Runs are the leading arguments that do not start with --.
# viz_slot_runs is the exception: all runs go to one job, as --runs.
#
# Tools (script, time, cpus, memory, default args placed before yours):
#   probe              probe.py               1h  8  64GB
#   viz_slot_runs      viz_slot_runs.py       1h  8  64GB
#
# Example: bash submit.sh probe GOLeWM-pusht-4slots-s{3072,3073,3074} --slurm
# Example: bash submit.sh viz_slot_runs GOLeWM-pusht-4slots-s{3072,3073,3074} --labels a b c
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/jobs.sh" "$@"; set -- "${JOB_ARGS[@]}"

USAGE="usage: $0 <tool> <run-or-ckpt> [<run-or-ckpt> ...] [tool args...] [--slurm|--local]"
TOOL="${1:?${USAGE}}"
shift

DEFAULTS=()
case "${TOOL}" in
  probe)            SCRIPT=probe.py;              RES=(1:00:00 8 64GB) ;;
  viz_slot_runs)    SCRIPT=viz_slot_runs.py;      RES=(1:00:00 8 64GB) ;;
  *) echo "unknown tool: ${TOOL}" >&2; echo "${USAGE}" >&2; exit 1 ;;
esac

RUNS=()
while (( $# > 0 )) && [[ "$1" != --* ]]; do
  RUNS+=("$1")
  shift
done
if (( ${#RUNS[@]} == 0 )); then
  echo "${USAGE}" >&2
  exit 1
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS=(${DEFAULTS[@]+"${DEFAULTS[@]}"} "$@")
EXTRA_ARGS=""
(( ${#ARGS[@]} > 0 )) && printf -v EXTRA_ARGS '%q ' "${ARGS[@]}"

# submit_one <job name> <tool args before EXTRA_ARGS (already quoted)>
submit_one() {
  run_job "${1}" "${RES[@]}" <<EOF
cd "${REPO_DIR}"
export STABLEWM_HOME="${STABLEWM_HOME}"

echo "host=\$(hostname) job=\${SLURM_JOB_ID} tool=${TOOL} $2 extra=${EXTRA_ARGS}"
python ${SCRIPT} $2 --cache-dir ${CACHE_DIR} ${EXTRA_ARGS}

echo "host=\$(hostname) job=\${SLURM_JOB_ID} tool=${TOOL} done"
EOF
}

if [[ "${TOOL}" == viz_slot_runs ]]; then
  printf -v RUN_ARGS '%q ' "${RUNS[@]}"
  submit_one "${TOOL}_$(basename "${RUNS[0]%/}" .pt)_x${#RUNS[@]}" "--runs ${RUN_ARGS}"
  exit 0
fi

for run in "${RUNS[@]}"; do
  POLICY="$(latest_ckpt "${run}")"
  echo "tool=${TOOL} run=${run} policy=${POLICY}"
  submit_one "${TOOL}_$(basename "$(dirname "${POLICY}")")" "--policy $(printf '%q' "${POLICY}")"
done
