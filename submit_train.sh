#!/bin/bash
# Usage: bash submit_train.sh [train.py args...]
# Example: bash submit_train.sh --config-name golewm data=ogb img_size=64 run_name=my-run
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/jobs.sh" "$@"; set -- "${JOB_ARGS[@]}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CONFIG_NAME=""
RUN_NAME=""
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  a="${args[$i]}"
  case "$a" in
    run_name=*) RUN_NAME="${a#run_name=}" ;;
    --config-name=*) CONFIG_NAME="${a#--config-name=}" ;;
    --config-name)
      CONFIG_NAME="${args[$((i + 1))]:-}"
      ;;
  esac
done

# Run names: {GOLeWM|OC-RGB}-{pusht|ogb|tworoom|reacher}-{N}slots[-{tag}]-s{seed} (print_analysis.py relies on it).
NAME_RE='^(GOLeWM|OC-RGB)-(pusht|ogb|tworoom|reacher)-[0-9]+slots(-[A-Za-z0-9-]+)?-s[0-9]+$'
if [[ -n "${RUN_NAME}" && ! "${RUN_NAME}" =~ ${NAME_RE} ]]; then
  echo "warning: run_name=${RUN_NAME} does not follow {GOLeWM|OC-RGB}-{dataset}-{N}slots[-{tag}]-s{seed}" >&2
fi

if [[ -n "${RUN_NAME}" ]]; then
  JOB_NAME="train_${RUN_NAME}"
elif [[ -n "${CONFIG_NAME}" ]]; then
  JOB_NAME="train_${CONFIG_NAME}"
else
  JOB_NAME="train"
fi
JOB_NAME="${JOB_NAME:0:64}"

if (( $# > 0 )); then
  printf -v TRAIN_ARGS_STR '%q ' "$@"
else
  TRAIN_ARGS_STR=""
fi

run_job "${JOB_NAME}" 40:00:00 14 100GB <<EOF
cd "${REPO_DIR}"
export STABLEWM_HOME="${STABLEWM_HOME}"

echo "host=\$(hostname) job=\${SLURM_JOB_ID} args=${TRAIN_ARGS_STR}"
python train.py ${TRAIN_ARGS_STR}

echo "host=\$(hostname) job=\${SLURM_JOB_ID} done"
EOF
