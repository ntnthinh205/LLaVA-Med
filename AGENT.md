# AGENT.md — Project Guide for AI Coding Agents

## 1. Project Overview
This repository is a research fork of **Microsoft LLaVA-Med v1.5** (`microsoft/llava-med-v1.5-mistral-7b`), structured for clean, reproducible **zero-shot benchmarking and future model improvements on Bone X-ray datasets** running on **Cloud NVIDIA GPUs** (Kaggle T4 x2, Google Colab, and rented Linux GPU servers).

- **Active Benchmarks**:
  - **FracAtlas**: Musculoskeletal bone fracture X-ray detection (`dataset.csv` + `images/Fractured/` & `images/Non_fractured/`).
  - **BTXRD**: Primary bone tumor X-ray detection (`dataset.xlsx` + `images/`).
- **Target Compute**: Cloud NVIDIA CUDA GPUs. The local macOS `.venv` (Python 3.11) is strictly for code editing, syntax checks, and unit tests — **do not add macOS/MPS inference workarounds unless explicitly requested**.

---

## 2. Repository Structure

```text
LLaVA-Med/
├── llava/                             # Upstream LLaVA-Med core (keep folder/class layout intact)
│   ├── model/
│   │   ├── builder.py                 # Model loader (fixed 4-bit/8-bit device_map & no .to() on bnb)
│   │   ├── llava_arch.py              # Multimodal vision-text token fusion
│   │   ├── language_model/llava_mistral.py
│   │   ├── multimodal_encoder/        # CLIP Vision Tower + builder.py
│   │   └── multimodal_projector/      # MLP Connector + builder.py
│   └── eval/model_vqa.py              # Batch VQA inference (--load-4bit/--load-8bit, multi-GPU chunking)
├── configs/                           # Unified YAML experiment configs (1 file per experiment)
│   ├── fracatlas.yaml
│   └── btxrd.yaml
├── scripts/
│   ├── setup_kaggle_colab.sh          # Cloud install via requirements.txt (keeps preinstalled CUDA PyTorch)
│   ├── prepare_datasets.py            # Data Adapter layer: FracAtlas / BTXRD -> test.jsonl + images/ + metadata.json
│   ├── run_baseline_multi_gpu.sh      # Config-driven runner (quant: auto + multi-GPU parallel chunking)
│   ├── run_baseline.sh                # Simple 1-GPU runner
│   └── eval_vqa.py                    # Decoupled evaluator (Closed Acc, Sensitivity/Specificity/Precision/Binary F1, W&B)
├── notebooks/
│   └── baseline_kaggle_colab.ipynb    # Generic 1-click cloud notebook controlled solely by CONFIG_FILE
├── requirements.txt                   # Single source of truth synced across local .venv and cloud
├── EXPERIMENTS.md                     # Human-readable experiment log table
├── README.md                          # Team quickstart guide (upstream README preserved at docs/README_UPSTREAM.md)
└── data/                              # Upstream Microsoft Git LFS files (~800 MB) — NOT required
```

---

## 3. Core Engineering Rules (Must Follow)

### A. Layered Separation & Config-Driven Design
1. **Unified YAML Schema**: Every file in `configs/*.yaml` MUST share the exact same key structure:
   ```yaml
   exp_name: <experiment_name>
   wandb_project: llava-med-bone-xray

   data:
     dataset: <fracatlas|btxrd>
     input_dir: <exact_path_to_dataset_dir>
     split: test
     balanced: <true|false>
     max_samples: <int|null>
     seed: 42
     prompt: <string>

   model:
     model_path: microsoft/llava-med-v1.5-mistral-7b
     conv_mode: mistral_instruct
     quant: auto # auto (<20GB VRAM -> 4bit, >=20GB -> fp16) | 4bit | 8bit | fp16
     temperature: 0.0
     max_new_tokens: 128
   ```
2. **Keep Storage Format Out of Configs**: Dataset-specific physical layout details (`dataset.csv`, `images/Fractured`, `images/Non_fractured`, `dataset.xlsx`, `images/`) belong **only** inside the adapter layer (`scripts/prepare_datasets.py`), never in `configs/*.yaml`.
3. **Keep the Notebook Generic**: Never add dataset-specific `if/else` branches to `notebooks/baseline_kaggle_colab.ipynb`. Switching datasets or experiments must require changing only `CONFIG_FILE` (and optionally `INPUT_DIR`).
4. **Keep Inference and Evaluation Decoupled**:
   - `model_vqa.py` writes raw predictions to `answers.jsonl`.
   - `eval_vqa.py` reads `test.jsonl` + `answers.jsonl` + `run_config.yaml` and produces `metrics.json` + W&B logs (metrics can be changed without re-running GPU inference).

### B. Strict & Explicit Data Handling (No Magic)
- **No auto-downloading datasets**: Datasets are downloaded by the user and mounted via local disk or Kaggle Input. Do not add network download logic in `scripts/prepare_datasets.py`.
- **No recursive scanning or guessing**: Do not use `os.walk`, `glob`, or filename/folder-name heuristics. `input_dir` must point directly to the exact dataset directory; fail fast with a clear error if expected files are missing.
- **Standardized Intermediate Format**: Every dataset adapter in `scripts/prepare_datasets.py` outputs:
  - `<output_dir>/<split>.jsonl` with fields: `question_id`, `dataset`, `image`, `orig_image`, `text`, `answer`, `answer_type` (`CLOSED`), plus dataset-specific metadata (`body_part` for FracAtlas, `tumor_type` for BTXRD)
  - `<output_dir>/images/` (symlinks by default; pass `--copy-images` when creating a standalone Kaggle Dataset)
  - `<output_dir>/metadata.json`

### C. Model Architecture Modification Rules
- **Do not refactor `llava/` directory structure or rename checkpoint module paths** (`vision_tower`, `mm_projector`, `LlavaMistralForCausalLM`) — doing so breaks Hugging Face pretrained checkpoint loading.
- **Branching Policy**:
  - Parameter/prompt/dataset changes → add a new YAML file in `configs/` on `main`.
  - Model architecture changes (`llava/model/`) → create a feature branch (`git checkout -b exp/<name>`), add new modules using the existing Factory/Builder pattern in `multimodal_encoder/builder.py` or `multimodal_projector/builder.py`, and gate them via config flags before merging.

### D. Environment, Git LFS & Secrets
- **Git LFS**: `.gitattributes` tracks `data/**` (~800 MB of upstream pretraining JSONs). Always clone on cloud with `GIT_LFS_SKIP_SMUDGE=1 git clone ...`.
- **Dependencies**: Edit `requirements.txt` (keep `bitsandbytes>=0.41.0; sys_platform == "linux"`, `openpyxl` for BTXRD `dataset.xlsx`, and Python 3.12-safe pins like `sentencepiece>=0.1.99`, `tokenizers>=0.15.0,<0.19`, `accelerate>=0.26.0,<0.31.0`). Never overwrite cloud PyTorch CUDA in `scripts/setup_kaggle_colab.sh`.
- **Secrets & Large Outputs**: Never hardcode `WANDB_API_KEY` (use env var / Kaggle Secrets / Colab Secrets). Keep `results/`, `outputs/`, `checkpoints/`, `wandb/`, `.venv/` in `.gitignore`.

---

## 4. End-to-End Pipeline Flow
1. **Setup**: `scripts/setup_kaggle_colab.sh` → installs `requirements.txt` + editable `llava_med` (`-e . --no-deps`).
2. **Prepare Data**: `scripts/prepare_datasets.py --config-file <cfg.yaml> --output-dir <dir>` → `<dir>/test.jsonl`, `<dir>/images/`, `<dir>/metadata.json`.
3. **Inference**: `CONFIG_FILE=<cfg.yaml> QUESTION_FILE=... IMAGE_FOLDER=... ANSWERS_FILE=... bash scripts/run_baseline_multi_gpu.sh` → auto-detects VRAM (`quant: auto`) and GPU count (parallel chunks on T4 x2) → `answers.jsonl`.
4. **Evaluation & W&B**: `scripts/eval_vqa.py --gt-file ... --answers-file ... --output-file metrics.json --config-file ... --image-folder ... [--wandb-project ... --wandb-run-name ...]` → logs Closed Accuracy, `sensitivity_recall`, `specificity`, `precision`, `binary_f1`, `TP/TN/FP/FN`, `yes_no_unparsed`, and a visual `predictions_sample` W&B Table.

---

## 5. Checklist When Adding a New Bone X-ray Dataset
1. Add an explicit loader function (e.g., `load_mura_records(input_dir)`) in `scripts/prepare_datasets.py` reusing `export_binary_dataset()`.
2. Add a single YAML config in `configs/<dataset>.yaml` matching the exact unified schema in Section 3A.
3. Do **not** modify `notebooks/baseline_kaggle_colab.ipynb`, `run_baseline_multi_gpu.sh`, or `eval_vqa.py` unless introducing a new evaluation task type (e.g., bounding-box IoU or free-text radiology report metrics).

---

## 6. Local Verification Commands
Use `.venv/bin/python` for all local checks before committing:

```bash
.venv/bin/python -m py_compile llava/model/builder.py llava/eval/model_vqa.py scripts/prepare_datasets.py scripts/eval_vqa.py
bash -n scripts/setup_kaggle_colab.sh scripts/run_baseline.sh scripts/run_baseline_multi_gpu.sh
.venv/bin/python -c "
import json, yaml
json.load(open('notebooks/baseline_kaggle_colab.ipynb'))
schemas = []
for name in ('fracatlas', 'btxrd'):
    cfg = yaml.safe_load(open(f'configs/{name}.yaml'))
    schemas.append((tuple(sorted(cfg.keys())), tuple(sorted(cfg['data'].keys())), tuple(sorted(cfg['model'].keys()))))
assert len(set(schemas)) == 1, schemas
print('All checks passed!')
"
```
