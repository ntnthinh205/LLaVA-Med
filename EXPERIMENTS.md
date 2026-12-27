# Experiment Log — Bone X-ray (FracAtlas & BTXRD)

Theo dõi các lần chạy zero-shot baseline và thử nghiệm cải tiến (dùng cấu hình YAML trong `configs/`).

| Date | Exp ID | Dataset | Config | Commit | Hardware | Acc (%) | Sensitivity (%) | Specificity (%) | Precision (%) | Binary F1 (%) | W&B Project | Notes |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2026-12-25 | `fracatlas_zeroshot` | FracAtlas (400 bal.: 200/200) | `configs/fracatlas.yaml` | `9b466d2` | Kaggle T4 x2 (4-bit) | `50.00` | `100.00` | `0.00` | `50.00` | `66.67` | `llava-med-bone-xray` | TP=200, FP=200, TN=0, FN=0 — 100% Yes-bias |
| 2026-12-27 | `fracatlas_zeroshot_neutral` | FracAtlas (400 bal.: 200/200) | `configs/fracatlas_neutral.yaml` | `0e33bb5` | Kaggle T4 x2 (4-bit, FP16 proj) | `50.00` | `0.00` | `100.00` | `-` | `0.00` | `llava-med-bone-xray` | TP=0, FP=0, TN=200, FN=200 — confirms 100% prompt-order bias even with clean FP16 mm_projector |
| 2026-12-25 | `btxrd_zeroshot` | BTXRD (400 bal.: 200/200) | `configs/btxrd.yaml` | `9b466d2` | Kaggle T4 x2 (4-bit) | `50.00` | `100.00` | `0.00` | `50.00` | `66.67` | `llava-med-bone-xray` | TP=200, FP=200, TN=0, FN=0 — 100% Yes-bias |
| 2026-12-25 | `btxrd_zeroshot_neutral` | BTXRD (400 bal.: 200/200) | `configs/btxrd_neutral.yaml` | `HEAD` | Kaggle T4 x2 (4-bit, 24 tok) | `50.00` | `0.00` | `100.00` | `-` | `0.00` | `llava-med-bone-xray` | TP=0, FP=0, TN=200, FN=200 — flips to 100% No-bias (proves prompt-order bias) |
