# LLaVA-Med v1.5 — Bone X-ray Zero-Shot Baseline (FracAtlas & BTXRD)

Repo này fork từ **Microsoft LLaVA-Med v1.5** (`microsoft/llava-med-v1.5-mistral-7b`), được tổ chức gọn nhẹ để nhóm chạy **zero-shot baseline & thử nghiệm cải tiến** trên **X-quang xương** (**FracAtlas** — gãy xương, **BTXRD** — u xương) trên **Kaggle, Google Colab và GPU cho thuê**.

> Tài liệu gốc của Microsoft LLaVA-Med được giữ nguyên tại [docs/README_UPSTREAM.md](docs/README_UPSTREAM.md).

---

## 1. Cấu trúc dự án

```text
LLaVA-Med/
├── llava/                             # Code lõi LLaVA-Med (đã fix 4-bit/8-bit & multi-GPU)
├── configs/                           # 1 file YAML / thí nghiệm (chung 1 schema duy nhất)
│   ├── fracatlas.yaml                 # FracAtlas — phát hiện gãy xương X-quang
│   └── btxrd.yaml                     # BTXRD — phát hiện u xương X-quang
├── scripts/
│   ├── setup_kaggle_colab.sh          # Cài thư viện từ requirements.txt (giữ nguyên PyTorch CUDA)
│   ├── prepare_datasets.py            # Adapter chuẩn hóa FracAtlas / BTXRD -> test.jsonl + images/
│   ├── run_baseline_multi_gpu.sh      # Đọc YAML, tự chọn 4-bit/FP16 theo VRAM & chia song song đa GPU
│   ├── run_baseline.sh                # Chạy đơn giản 1 GPU
│   └── eval_vqa.py                    # Chấm Accuracy, Sensitivity, Specificity, Precision, Binary F1 + log W&B
├── notebooks/
│   └── baseline_kaggle_colab.ipynb    # Notebook 1-click cho Kaggle / Colab
├── requirements.txt                   # Thư viện dùng chung cho local .venv và cloud
├── AGENT.md                           # Tài liệu quy ước dự án cho AI coding agents
├── EXPERIMENTS.md                     # Bảng tổng hợp kết quả thí nghiệm của nhóm
└── docs/README_UPSTREAM.md            # README gốc của Microsoft LLaVA-Med
```

---

## 2. Cách chạy nhanh trên Kaggle / Google Colab (Khuyên dùng)

### Bước 1: Import Notebook & gắn Dataset
1. Import [`notebooks/baseline_kaggle_colab.ipynb`](notebooks/baseline_kaggle_colab.ipynb) lên Kaggle (hoặc Colab).
2. Bấm **Add Input** gắn bộ dữ liệu **FracAtlas** hoặc **BTXRD**.
3. Kiểm tra đường dẫn thư mục dataset khớp `data.input_dir` trong [`configs/fracatlas.yaml`](configs/fracatlas.yaml) hoặc [`configs/btxrd.yaml`](configs/btxrd.yaml) (hoặc ghi đè nhanh bằng biến `INPUT_DIR` ở Cell 4).

### Bước 2: Cấu hình GPU & W&B Secrets
- **Kaggle**: **Accelerator → GPU T4 x2**, **Internet → ON**, **Add-ons → Secrets** thêm `WANDB_API_KEY` (lấy tại https://wandb.ai/authorize).
- **Colab**: **Runtime → T4 / L4 / A100**, thêm `WANDB_API_KEY` ở mục **Secrets** (biểu tượng chìa khóa cột trái).

### Bước 3: Chọn config & bấm **Run All**
Ở Cell 4, chọn đúng 1 dòng:
```python
CONFIG_FILE = "configs/fracatlas.yaml"  # hoặc "configs/btxrd.yaml"
```
Notebook tự động cài môi trường, chuẩn bị dữ liệu, chạy suy luận song song (tự chọn 4-bit trên T4 16 GB hoặc FP16 trên GPU ≥ 20 GB), chấm chỉ số y khoa (`closed_accuracy`, `sensitivity_recall`, `specificity`, `precision`, `binary_f1`) và đẩy bảng 50 ảnh soi lỗi lên **W&B** (`llava-med-bone-xray`).

---

## 3. Cách chạy trên GPU cho thuê (Vast.ai / RunPod / Server Linux)

```bash
# 1. Clone repo (luôn kèm GIT_LFS_SKIP_SMUDGE=1 để bỏ qua ~800MB data train gốc)
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/ntnthinh205/LLaVA-Med.git
cd LLaVA-Med

# 2. Cài thư viện
bash scripts/setup_kaggle_colab.sh

# 3. (Tùy chọn) Đăng nhập W&B
export WANDB_API_KEY="your_wandb_api_key"

# 4. Chuẩn bị dữ liệu (trỏ --input-dir tới thư mục FracAtlas hoặc BTXRD trên server)
python3 scripts/prepare_datasets.py \
    --config-file configs/fracatlas.yaml \
    --input-dir /path/to/FracAtlas \
    --output-dir results/data/fracatlas

# 5. Chạy suy luận (quant: auto tự chạy FP16 trên GPU >= 20GB hoặc 4-bit trên T4 16GB)
CONFIG_FILE=configs/fracatlas.yaml \
QUESTION_FILE=results/data/fracatlas/test.jsonl \
IMAGE_FOLDER=results/data/fracatlas/images \
ANSWERS_FILE=results/fracatlas_zeroshot/answers.jsonl \
bash scripts/run_baseline_multi_gpu.sh

# 6. Chấm điểm & đẩy log lên W&B
python3 scripts/eval_vqa.py \
    --gt-file results/data/fracatlas/test.jsonl \
    --answers-file results/fracatlas_zeroshot/answers.jsonl \
    --output-file results/fracatlas_zeroshot/metrics.json \
    --config-file configs/fracatlas.yaml \
    --image-folder results/data/fracatlas/images \
    --wandb-project llava-med-bone-xray \
    --wandb-run-name fracatlas_zeroshot
```

---

## 4. Quy ước làm việc nhóm
1. **Luôn clone bằng `GIT_LFS_SKIP_SMUDGE=1`** (không cần tải thư mục `data/` gốc ~800 MB).
2. **Đổi tham số / prompt / bộ dữ liệu** → tạo file YAML mới trong `configs/` theo đúng schema chung (giữ nguyên nhánh `main`).
3. **Sửa kiến trúc mô hình (`llava/model/`)** → tách nhánh mới (`git checkout -b exp/<ten-y-tuong>`), thêm module mới qua Builder pattern, không refactor phá cấu trúc thư mục `llava/`.
4. **Không commit file nặng / secrets**: `results/`, `outputs/`, `checkpoints/`, `wandb/`, `.venv/` đã nằm trong `.gitignore`.
5. **Ghi log kết quả**: Cập nhật bảng trong [`EXPERIMENTS.md`](EXPERIMENTS.md) sau mỗi lần chạy chính.
