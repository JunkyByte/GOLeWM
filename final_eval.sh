#!/bin/bash
# Usage: bash final_eval.sh <exp_folder> <dataset_name> [--img-size N] [--num-eval N] [--use-global-predictor]
# Example: bash final_eval.sh GOLeWM-ogb-4slots-s3072 cube
# Example: bash final_eval.sh GOLeWM-ogb-4slots-s3072 cube --num-eval 250
# Example: bash final_eval.sh GOLeWM-ogb-4slots-s3072 cube --use-global-predictor
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/jobs.sh" "$@"; set -- "${JOB_ARGS[@]}"

USAGE="$0 <exp_folder> <dataset_name> [--img-size N] [--num-eval N] [--use-global-predictor]"
EXP="${1:?usage: ${USAGE}}"
CONFIG_NAME="${2:?usage: ${USAGE}}"
shift 2

IMG_SIZE="${IMG_SIZE:-192}"
NUM_EVAL="${NUM_EVAL:-50}"
SEEDS="${SEEDS:-42 100 2026 3407 1234 4444}"
GLOBAL_FLAG=""

while (( $# > 0 )); do
  case "$1" in
    --img-size)
      IMG_SIZE="${2:?--img-size requires a value}"
      shift 2
      ;;
    --img-size=*)
      IMG_SIZE="${1#--img-size=}"
      shift
      ;;
    --num-eval)
      NUM_EVAL="${2:?--num-eval requires a value}"
      shift 2
      ;;
    --num-eval=*)
      NUM_EVAL="${1#--num-eval=}"
      shift
      ;;
    --use-global-predictor)
      GLOBAL_FLAG="--use-global-predictor"
      shift
      ;;
    *)
      echo "unknown arg: $1" >&2
      exit 1
      ;;
  esac
done

RESULT_CFG="${CONFIG_NAME}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

POLICY="$(latest_ckpt "${EXP}")"

echo "exp=${EXP} config=${RESULT_CFG} policy=${POLICY} seeds=${SEEDS} num_eval=${NUM_EVAL}"

read -r -a SEED_ARR <<< "${SEEDS}"
for SEED in "${SEED_ARR[@]}"; do
  JSON_PATH="${REPO_DIR}/outputs/results/final/${EXP}/${RESULT_CFG}/seed_${SEED}.json"
  JOB_NAME="final_${RESULT_CFG}_${EXP}_s${SEED}"
  run_job "${JOB_NAME}" 1:00:00 8 64GB <<EOF
cd "${REPO_DIR}"
export STABLEWM_HOME="${STABLEWM_HOME}"

echo "host=\$(hostname) job=\${SLURM_JOB_ID} config=${RESULT_CFG} policy=${POLICY} seed=${SEED} num_eval=${NUM_EVAL}"
python eval.py \\
  --config-name=${CONFIG_NAME} \\
  policy=${POLICY} \\
  cache_dir=${CACHE_DIR} \\
  eval.img_size=${IMG_SIZE} \\
  eval.num_eval=${NUM_EVAL} \\
  seed=${SEED} \\
  ++output.json_path='${JSON_PATH}' \\
  ${GLOBAL_FLAG}

echo "host=\$(hostname) job=\${SLURM_JOB_ID} config=${RESULT_CFG} policy=${POLICY} seed=${SEED} done"
EOF
done
