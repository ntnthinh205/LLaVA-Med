#!/usr/bin/env bash
set -euo pipefail

# Configurable baseline runner for LLaVA-Med v1.5
MODEL_PATH="${MODEL_PATH:-microsoft/llava-med-v1.5-mistral-7b}"
CONV_MODE="${CONV_MODE:-mistral_instruct}"
QUESTION_FILE="${QUESTION_FILE:?Please set QUESTION_FILE=/path/to/questions.jsonl}"
IMAGE_FOLDER="${IMAGE_FOLDER:?Please set IMAGE_FOLDER=/path/to/images}"
ANSWERS_FILE="${ANSWERS_FILE:-results/baseline/answers.jsonl}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
QUANT_FLAG="${QUANT_FLAG:---load-4bit}" # Set QUANT_FLAG="" for FP16 or "--load-8bit" for 8-bit

mkdir -p "$(dirname "$ANSWERS_FILE")"

PYTHONPATH=. python llava/eval/model_vqa.py \
    --conv-mode "$CONV_MODE" \
    --model-path "$MODEL_PATH" \
    --question-file "$QUESTION_FILE" \
    --image-folder "$IMAGE_FOLDER" \
    --answers-file "$ANSWERS_FILE" \
    --temperature "$TEMPERATURE" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    $QUANT_FLAG
