#!/usr/bin/env bash
set -euo pipefail

# Clean dependency install for Kaggle / Google Colab without overwriting preinstalled CUDA PyTorch.
pip install -q --upgrade pip
pip install -q \
    "transformers==4.36.2" \
    "tokenizers>=0.15.0" \
    "sentencepiece==0.1.99" \
    "accelerate==0.21.0" \
    "peft==0.4.0" \
    "bitsandbytes>=0.41.0" \
    "einops==0.6.1" \
    "einops-exts==0.0.4" \
    "timm==0.9.12" \
    "shortuuid" \
    "protobuf" \
    "tqdm"

pip install -q -e . --no-deps

echo "Setup complete! Checking GPU..."
python -c "import torch; print('CUDA available:', torch.cuda.is_available(), '| Devices:', torch.cuda.device_count())"
