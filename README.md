# LLaVA-Med v1.5 — Cloud Baseline & Benchmark Guide

Repo này fork từ **Microsoft LLaVA-Med v1.5** (`microsoft/llava-med-v1.5-mistral-7b`), đã được đóng gói sẵn để nhóm chạy **baseline & benchmark** nhanh, tái lập được (reproducible) trên **Kaggle, Google Colab và GPU cho thuê (Vast.ai / RunPod / Linux server)**.

> Tài liệu gốc của Microsoft LLaVA-Med được giữ nguyên tại [docs/README_UPSTREAM.md](docs/README_UPSTREAM.md).

---

## 1. Cấu trúc dự án

```text
LLaVA-Med/
├── llava/                             # Code lõi của LLaVA-Med (đã fix 4-bit/8-bit & multi-GPU)
├── configs/                           # 1 file YAML / dataset (chứa cả data + model + quant: auto)
│   ├── fracatlas.yaml                 # X-quang gãy xương FracAtlas (zero-shot)
│   ├── vqa_rad.yaml                   # Medical VQA-RAD
│   ├── slake.yaml                     # Medical SLAKE-EN
│   └── pathvqa.yaml                   # Medical PathVQA
├── requirements.txt                   # Thư viện dùng chung cho local & cloud
├── scripts/
│   ├── setup_kaggle_colab.sh          # Cài thư viện chuẩn (tương thích Python 3.12 trên cloud)
│   ├── prepare_datasets.py            # Chuẩn hóa VQA-RAD (từ Kaggle Input hoặc Hugging Face)
│   ├── run_baseline.sh                # Chạy suy luận 1 GPU
│   ├── run_baseline_multi_gpu.sh      # Đọc YAML config, tự chia song song nếu có >= 2 GPU
│   └── eval_vqa.py                    # Chấm Closed Accuracy, Open Recall/F1 + log W&B
├── notebooks/
│   └── baseline_kaggle_colab.ipynb    # Notebook chạy 1-click cho Kaggle / Google Colab
├── docs/
│   └── README_UPSTREAM.md             # README gốc của bài báo LLaVA-Med
└── EXPERIMENTS.md                     # Bảng tổng hợp kết quả các lần chạy của nhóm
```

---

## 2. Cách chạy nhanh trên Kaggle / Google Colab (Khuyên dùng)

### Bước 1: Import Notebook
Mở file [`notebooks/baseline_kaggle_colab.ipynb`](notebooks/baseline_kaggle_colab.ipynb) trên **Kaggle** hoặc **Google Colab**.

### Bước 2: Bật cấu hình phần cứng & Secrets
- **Trên Kaggle**:
  1. **Accelerator**: chọn **GPU T4 x2** (hoặc P100).
  2. **Internet**: bật **ON**.
  3. **Add Input** *(tùy chọn)*: gắn Kaggle Dataset `vqa-rad` nếu đã lưu sẵn (nếu không gắn, notebook sẽ tự tải từ Hugging Face).
  4. **Add-ons → Secrets** *(tùy chọn)*: thêm secret tên `WANDB_API_KEY` (lấy tại https://wandb.ai/authorize) và tick bật để tự động log kết quả lên W&B.
- **Trên Google Colab**:
  1. **Runtime → Change runtime type**: chọn **T4 GPU** (hoặc L4 / A100).
  2. **Secrets (biểu tượng chìa khóa cột trái)** *(tùy chọn)*: thêm `WANDB_API_KEY` và bật **Notebook access**.

### Bước 3: Bấm **Run All**
Notebook sẽ tự động chạy toàn bộ pipeline:
1. Clone repo nhanh (bỏ qua ~700 MB dữ liệu train Git LFS).
2. Cài môi trường tương thích Python 3.12 mà không ghi đè PyTorch CUDA.
3. Chuẩn bị tập test **VQA-RAD** (`test.jsonl` + `images/`).
4. Chạy suy luận `llava-med-v1.5-mistral-7b` (tự chia 2 GPU nếu dùng Kaggle T4 x2).
5. Chấm điểm **Closed Accuracy / Open Recall / Open F1**, lưu `metrics.json` và đẩy bảng 50 ảnh dự đoán lên **W&B**.

---

## 3. Cách chạy trên GPU cho thuê (Vast.ai / RunPod / Server Linux)

Chạy lần lượt các lệnh sau trên terminal (khuyên dùng ảnh Docker PyTorch CUDA):

```bash
# 1. Clone repo (luôn kèm GIT_LFS_SKIP_SMUDGE=1 để không tải ~700MB data train)
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/ntnthinh205/LLaVA-Med.git
cd LLaVA-Med

# 2. Cài thư viện
bash scripts/setup_kaggle_colab.sh

# 3. (Tùy chọn) Đăng nhập W&B
export WANDB_API_KEY="your_wandb_api_key"

# 4. Chuẩn bị dữ liệu từ file YAML config
python3 scripts/prepare_datasets.py \
    --config-file configs/vqa_rad.yaml \
    --output-dir results/data/vqa_rad

# 5. Chạy suy luận baseline (quant: auto tự chọn 4-bit trên T4 16GB hoặc FP16 trên GPU >= 24GB)
CONFIG_FILE=configs/vqa_rad.yaml \
QUESTION_FILE=results/data/vqa_rad/test.jsonl \
IMAGE_FOLDER=results/data/vqa_rad/images \
ANSWERS_FILE=results/vqa_rad_baseline/answers.jsonl \
bash scripts/run_baseline_multi_gpu.sh

# 6. Chấm điểm & đẩy log lên W&B
python3 scripts/eval_vqa.py \
    --gt-file results/data/vqa_rad/test.jsonl \
    --answers-file results/vqa_rad_baseline/answers.jsonl \
    --output-file results/vqa_rad_baseline/metrics.json \
    --config-file configs/vqa_rad.yaml \
    --image-folder results/data/vqa_rad/images \
    --wandb-project llava-med-baseline \
    --wandb-run-name vqa_rad_baseline
```
*(Nếu không dùng W&B, bỏ 2 dòng `--wandb-project` và `--wandb-run-name` ở bước 6).*

---

## 4. Chọn cấu hình YAML (`configs/*.yaml`)

Mỗi bộ dữ liệu chỉ có **1 file YAML duy nhất** (`configs/fracatlas.yaml`, `configs/vqa_rad.yaml`, `configs/slake.yaml`, `configs/pathvqa.yaml`). Chế độ `model.quant: auto` tự động chọn:
- **GPU < 20 GB VRAM** (Kaggle/Colab T4 15–16 GB) → tự bật `--load-4bit`.
- **GPU ≥ 20 GB VRAM** (L4, A100, RTX 3090/4090) → tự chạy **full FP16**.

*(Muốn ép thủ công thì đổi `quant: 4bit` / `8bit` / `fp16` trong YAML hoặc truyền `QUANT_FLAG="--load-8bit"` khi chạy).*

---

## 5. Quy ước làm việc nhóm (Git & Experiment Tracking)

1. **Luôn clone bằng `GIT_LFS_SKIP_SMUDGE=1`**: Thư mục `data/` trong repo gốc dùng Git LFS (~700–800 MB dữ liệu train từ đầu) không cần thiết cho việc chạy baseline VQA-RAD.
2. **Đổi tham số / prompt / dataset → tạo file YAML mới trong `configs/`** (giữ nguyên nhánh `main`).
3. **Sửa kiến trúc mô hình trong `llava/model/` → tách nhánh mới**:
   ```bash
   git checkout -b exp/<ten-y-tuong>
   ```
   Chỉ merge về `main` khi đã chạy ổn định và có kết quả so sánh rõ ràng với baseline.
4. **Không commit file nặng**: `results/`, `outputs/`, `checkpoints/`, `wandb/` đã nằm trong `.gitignore`.
5. **Ghi lại kết quả**: Sau mỗi lần chạy quan trọng, cập nhật 1 dòng vào [`EXPERIMENTS.md`](EXPERIMENTS.md) kèm commit hash và link W&B Run.

---

## 6. Lỗi thường gặp (Troubleshooting)

- **`git-lfs: command not found` khi clone**: Chạy lại với `GIT_LFS_SKIP_SMUDGE=1 git clone ...` (không cần cài `git-lfs`).
- **`CUDA Out of Memory` trên GPU T4 (15–16 GB)**: Chắc chắn đang dùng `configs/vqa_rad_baseline_4bit.yaml` (có `quant_flag: "--load-4bit"`).
- **Lỗi build `sentencepiece` trên Python 3.12**: Dùng `bash scripts/setup_kaggle_colab.sh` thay vì `pip install -e .` trực tiếp.
- **Chưa có `WANDB_API_KEY`**: Notebook vẫn chạy và chấm điểm bình thường, kết quả lưu tại `metrics.json` và `answers.jsonl`.
