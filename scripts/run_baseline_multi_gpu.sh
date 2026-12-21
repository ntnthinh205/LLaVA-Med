#!/usr/bin/env bash
set -euo pipefail

# Multi-GPU (e.g., Kaggle T4 x2) or single-GPU baseline runner for LLaVA-Med v1.5
MODEL_PATH="${MODEL_PATH:-microsoft/llava-med-v1.5-mistral-7b}"
CONV_MODE="${CONV_MODE:-mistral_instruct}"
QUESTION_FILE="${QUESTION_FILE:?Please set QUESTION_FILE=/path/to/questions.jsonl}"
IMAGE_FOLDER="${IMAGE_FOLDER:?Please set IMAGE_FOLDER=/path/to/images}"
ANSWERS_FILE="${ANSWERS_FILE:-/kaggle/working/answers.jsonl}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
QUANT_FLAG="${QUANT_FLAG:---load-4bit}" # "" for FP16, "--load-4bit", or "--load-8bit"

# Auto-detect GPU count unless NUM_GPUS is explicitly provided
if [[ -z "${NUM_GPUS:-}" ]]; then
    NUM_GPUS=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
fi

ANS_DIR="$(dirname "$ANSWERS_FILE")"
mkdir -p "$ANS_DIR"

if [[ "$NUM_GPUS" -le 1 ]]; then
    echo "Running on 1 GPU..."
    PYTHONPATH=. python llava/eval/model_vqa.py \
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

echo "Running in parallel across ${NUM_GPUS} GPUs..."
TMP_DIR="${ANS_DIR}/.chunks_$$"
mkdir -p "$TMP_DIR"
PIDS=()

for IDX in $(seq 0 $((NUM_GPUS - 1))); do
    CHUNK_FILE="${TMP_DIR}/chunk_${IDX}.jsonl"
    CUDA_VISIBLE_DEVICES="$IDX" PYTHONPATH=. python llava/eval/model_vqa.py \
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
