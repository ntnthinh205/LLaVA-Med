# Experiment Log — Bone X-ray (FracAtlas & BTXRD)

Theo dõi các lần chạy zero-shot baseline và thử nghiệm cải tiến (dùng cấu hình YAML trong `configs/`).

| Date | Exp ID | Dataset | Config | Commit | Hardware | Acc (%) | Sensitivity (%) | Specificity (%) | Precision (%) | Binary F1 (%) | W&B Project | Notes |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2026-12-25 | `fracatlas_zeroshot` | FracAtlas (400 bal.: 200/200) | `configs/fracatlas.yaml` | `9b466d2` | Kaggle T4 x2 (4-bit) | `50.00` | `100.00` | `0.00` | `50.00` | `66.67` | `llava-med-bone-xray` | TP=200, FP=200, TN=0, FN=0 — 100% Yes-bias |
| YYYY-MM-DD | `fracatlas_zeroshot_neutral` | FracAtlas (400 bal.: 200/200) | `configs/fracatlas_neutral.yaml` | `<hash>` | Kaggle T4 x2 (4-bit) | `-` | `-` | `-` | `-` | `-` | `llava-med-bone-xray` | Ablation: neutral/de-biased prompt |
| 2026-12-25 | `btxrd_zeroshot` | BTXRD (400 bal.: 200/200) | `configs/btxrd.yaml` | `9b466d2` | Kaggle T4 x2 (4-bit) | `50.00` | `100.00` | `0.00` | `50.00` | `66.67` | `llava-med-bone-xray` | TP=200, FP=200, TN=0, FN=0 — 100% Yes-bias |
| YYYY-MM-DD | `btxrd_zeroshot_neutral` | BTXRD (400 bal.: 200/200) | `configs/btxrd_neutral.yaml` | `<hash>` | Kaggle T4 x2 (4-bit) | `-` | `-` | `-` | `-` | `-` | `llava-med-bone-xray` | Ablation: neutral/de-biased prompt |
