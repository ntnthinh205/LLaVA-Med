#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU (e.g., Kaggle T4 x2 or rented multi-GPU server) or single-GPU baseline runner
# Supports loading defaults from a YAML config via CONFIG_FILE=configs/vqa_rad_baseline_4bit.yaml
# Any explicitly passed environment variable overrides the YAML config.

if [[ -n "${CONFIG_FILE:-}" ]]; then
    if [[ ! -f "$CONFIG_FILE" ]]; then
        echo "ERROR: CONFIG_FILE not found: $CONFIG_FILE" >&2
        exit 1
    fi
    eval "$(python3 - "$CONFIG_FILE" <<'PY'
import shlex, sys, yaml
with open(sys.argv[1], "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f) or {}
mapping = {
    "model_path": "CFG_MODEL_PATH",
    "conv_mode": "CFG_CONV_MODE",
    "quant_flag": "CFG_QUANT_FLAG",
    "temperature": "CFG_TEMPERATURE",
    "max_new_tokens": "CFG_MAX_NEW_TOKENS",
}
for k, env_name in mapping.items():
    if k in cfg and cfg[k] is not None:
        print(f"{env_name}={shlex.quote(str(cfg[k]))}")
PY
)"
fi

MODEL_PATH="${MODEL_PATH:-${CFG_MODEL_PATH:-microsoft/llava-med-v1.5-mistral-7b}}"
CONV_MODE="${CONV_MODE:-${CFG_CONV_MODE:-mistral_instruct}}"
QUESTION_FILE="${QUESTION_FILE:?Please set QUESTION_FILE=/path/to/questions.jsonl}"
IMAGE_FOLDER="${IMAGE_FOLDER:?Please set IMAGE_FOLDER=/path/to/images}"
ANSWERS_FILE="${ANSWERS_FILE:-results/baseline/answers.jsonl}"
TEMPERATURE="${TEMPERATURE:-${CFG_TEMPERATURE:-0.0}}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-${CFG_MAX_NEW_TOKENS:-512}}"
QUANT_FLAG="${QUANT_FLAG-${CFG_QUANT_FLAG---load-4bit}}"

# Auto-detect GPU count unless NUM_GPUS is explicitly provided
if [[ -z "${NUM_GPUS:-}" ]]; then
    NUM_GPUS=$(python3 -c "import torch; print(max(1, torch.cuda.device_count()))")
fi

ANS_DIR="$(dirname "$ANSWERS_FILE")"
mkdir -p "$ANS_DIR"

echo "=== LLaVA-Med Baseline Runner ==="
echo "  Model         : $MODEL_PATH"
echo "  Conv Mode     : $CONV_MODE"
echo "  Quant Flag    : ${QUANT_FLAG:-<FP16>}"
echo "  Temperature   : $TEMPERATURE"
echo "  Max New Tokens: $MAX_NEW_TOKENS"
echo "  GPUs          : $NUM_GPUS"
echo "  Questions     : $QUESTION_FILE"
echo "  Images        : $IMAGE_FOLDER"
echo "  Output        : $ANSWERS_FILE"

if [[ "$NUM_GPUS" -le 1 ]]; then
    PYTHONPATH=. python3 llava/eval/model_vqa.py \
        --conv-mode "$CONV_MODE" \
        --model-path "$MODEL_PATH" \
        --question-file "$QUESTION_FILE" \
        --image-folder "$IMAGE_FOLDER" \
        --answers-file "$ANSWERS_FILE" \
        --temperature "$TEMPERATURE" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        $QUANT_FLAG
    exit 0
fi

TMP_DIR="${ANS_DIR}/.chunks_$$"
mkdir -p "$TMP_DIR"
PIDS=()

for IDX in $(seq 0 $((NUM_GPUS - 1))); do
    CHUNK_FILE="${TMP_DIR}/chunk_${IDX}.jsonl"
    CUDA_VISIBLE_DEVICES="$IDX" PYTHONPATH=. python3 llava/eval/model_vqa.py \
        --conv-mode "$CONV_MODE" \
        --model-path "$MODEL_PATH" \
        --question-file "$QUESTION_FILE" \
        --image-folder "$IMAGE_FOLDER" \
        --answers-file "$CHUNK_FILE" \
        --num-chunks "$NUM_GPUS" \
        --chunk-idx "$IDX" \
        --temperature "$TEMPERATURE" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        $QUANT_FLAG &
    PIDS+=($!)
done

FAILED=0
for PID in "${PIDS[@]}"; do
    if ! wait "$PID"; then
        FAILED=1
    fi
done

if [[ "$FAILED" -ne 0 ]]; then
    echo "ERROR: One or more GPU workers failed." >&2
    exit 1
fi

: > "$ANSWERS_FILE"
for IDX in $(seq 0 $((NUM_GPUS - 1))); do
    cat "${TMP_DIR}/chunk_${IDX}.jsonl" >> "$ANSWERS_FILE"
done
rm -rf "$TMP_DIR"

echo "Merged ${NUM_GPUS} chunks into ${ANSWERS_FILE} ($(wc -l < "$ANSWERS_FILE") lines)."
