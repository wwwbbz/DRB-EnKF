#!/usr/bin/env bash
# From the project root: CAMELS_ROOT=... RUN_DIR=./runs/... bash run_drb_enkf.example.sh
set -euo pipefail

project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$project_root"
CAMELS_ROOT=${CAMELS_ROOT:?Set CAMELS_ROOT to the CAMELS-US data directory}
RUN_DIR=${RUN_DIR:?Set RUN_DIR to a run directory under this project}
RUN_DIR=$(realpath -e -- "$RUN_DIR")
if [[ ! -d "$RUN_DIR" || "$RUN_DIR" != "$project_root/"* ]]; then
    printf '%s\n' 'RUN_DIR must be an existing directory inside DRB-EnKF.' >&2
    exit 2
fi
MODEL=${MODEL:-LSTM}
case "$MODEL" in
    LSTM|GRU|Transformer|MLP|CNN) ;;
    *) printf 'Unsupported MODEL: %s\n' "$MODEL" >&2; exit 2 ;;
esac

TEST_NAME=${TEST_NAME:-drb_enkf}
FINETUNE_NAME=${FINETUNE_NAME:-}
for name in "$TEST_NAME" "${FINETUNE_NAME:-unused}"; do
    if [[ ! "$name" =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
        printf 'Use a directory name, not a path: %s\n' "$name" >&2
        exit 2
    fi
done

# The original --use_gpu parser uses type=bool; only an empty string is false.
device_args=(--use_gpu '')
if [[ -n "${GPU_ID:-}" ]]; then
    device_args=(--gpu "$GPU_ID")
fi
finetune_args=()
if [[ -n "$FINETUNE_NAME" ]]; then
    finetune_args=(--finetune_name "$FINETUNE_NAME")
fi

exec "${PYTHON_BIN:-python}" -B -u main.py \
    --stage test --test_mode single_enkf --test_name "$TEST_NAME" \
    --run_dir "$RUN_DIR" --model_id drb_enkf --model "$MODEL" --sub_model "${MODEL,,}" \
    --camels_root "$CAMELS_ROOT" --forcing_type separated \
    --dss_config_path "${BASINS_FILE:-data/basins_list/1.txt}" --dss_config_ds CAMELS-ALL \
    --freq d --past_len "${PAST_LEN:-15}" --pred_len 1 --batch_size 1 \
    --src_size "${SRC_SIZE:-6}" --static_size "${STATIC_SIZE:-27}" \
    --use_static "${USE_STATIC:-true}" --use_runoff "${USE_RUNOFF:-true}" \
    --num_workers "${NUM_WORKERS:-0}" "${device_args[@]}" "${finetune_args[@]}" \
    --enkf_eval_split "${ENKF_EVAL_SPLIT:-test}" \
    --enkf_n_ensemble "${ENKF_N_ENSEMBLE:-100}" \
    --enkf_obs_error_std "${ENKF_OBS_ERROR_STD:-0.02}" \
    --enkf_bias_rho "${ENKF_BIAS_RHO:-0.97}" \
    --enkf_bias_process_std "${ENKF_BIAS_PROCESS_STD:-0.01}" \
    --enkf_bias_init_std "${ENKF_BIAS_INIT_STD:-0.05}" \
    --enkf_bias_max_abs "${ENKF_BIAS_MAX_ABS:-3.0}" \
    --enkf_innovation_clip "${ENKF_INNOVATION_CLIP:-4.0}"
