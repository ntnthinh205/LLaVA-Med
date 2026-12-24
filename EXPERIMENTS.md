# Experiment Log

Theo dõi toàn bộ các lần chạy baseline và thử nghiệm trên các bộ benchmark của bài báo LLaVA-Med (dùng cấu hình YAML trong `configs/`).

| Date | Exp ID | Dataset | Config | Commit | Hardware | Closed Acc (%) | Open Recall (%) | Open F1 (%) | W&B Run | Notes |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| 2026-12-23 | `vqa_rad_baseline_4bit` | VQA-RAD (451) | `configs/vqa_rad_baseline_4bit.yaml` | `<hash>` | Kaggle T4 x2 | `~54.5` | `~33.5` | `~10.5` | `-` | Baseline 4-bit đầu tiên |
| YYYY-MM-DD | `slake_baseline_4bit` | SLAKE-EN (1,061) | `configs/slake_baseline_4bit.yaml` | `<hash>` | Kaggle T4 x2 | `-` | `-` | `-` | `-` | Baseline 4-bit SLAKE |
| YYYY-MM-DD | `pathvqa_baseline_4bit` | PathVQA (6,761) | `configs/pathvqa_baseline_4bit.yaml` | `<hash>` | Kaggle T4 x2 | `-` | `-` | `-` | `-` | Baseline 4-bit PathVQA |
| YYYY-MM-DD | `vqa_rad_baseline_fp16` | VQA-RAD (451) | `configs/vqa_rad_baseline_fp16.yaml` | `<hash>` | L4 / A100 / 4090 | `-` | `-` | `-` | `-` | Baseline full FP16 |
