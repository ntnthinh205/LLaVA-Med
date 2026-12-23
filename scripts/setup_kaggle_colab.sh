#!/usr/bin/env bash
set -euo pipefail

# Clean dependency install for Kaggle / Google Colab / rented CUDA GPU servers
# without overwriting preinstalled CUDA PyTorch.
pip install -q --upgrade pip
pip install -q \
    "transformers==4.36.2" \
    "tokenizers>=0.15.0,<0.19" \
    "sentencepiece>=0.1.99" \
    "accelerate>=0.26.0,<0.31.0" \
    "peft==0.4.0" \
    "bitsandbytes>=0.41.0" \
    "einops==0.6.1" \
    "einops-exts==0.0.4" \
    "timm==0.9.12" \
    "shortuuid" \
    "protobuf" \
    "tqdm" \
    "pyyaml" \
    "datasets" \
    "wandb"

pip install -q -e . --no-deps

echo "Setup complete! Environment summary:"
python -c "
import sys, torch, transformers, accelerate, bitsandbytes
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {props.name} ({props.total_memory / 1024**3:.1f} GB)')
print('transformers:', transformers.__version__, '| accelerate:', accelerate.__version__, '| bitsandbytes:', bitsandbytes.__version__)
"
