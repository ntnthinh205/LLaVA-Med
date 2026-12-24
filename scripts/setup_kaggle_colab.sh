#!/usr/bin/env bash
set -euo pipefail

# Clean dependency install for Kaggle / Google Colab / rented CUDA GPU servers
# using the shared requirements.txt without overwriting preinstalled CUDA PyTorch.
pip install -q --upgrade pip
pip install -q -r requirements.txt
pip install -q -e . --no-deps

echo "Setup complete! Environment summary:"
python3 -c "
import sys, torch, transformers, accelerate, bitsandbytes
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {props.name} ({props.total_memory / 1024**3:.1f} GB)')
print('transformers:', transformers.__version__, '| accelerate:', accelerate.__version__, '| bitsandbytes:', bitsandbytes.__version__)
"
