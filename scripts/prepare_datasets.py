#!/usr/bin/env python3
"""Prepare Bone X-ray benchmarks (FracAtlas, BTXRD) from explicit local / Kaggle directories
into standardized LLaVA-Med JSONL + images/ + metadata.json.

Supports:
  - --split test : Zero-shot benchmark export (backward compatible)
  - --split all  : Stratified disjoint 70/15/15 Train/Val/Test split (zero data leakage;
                   when balanced=True, oversamples minority class in train ONLY).

All dataset storage formats are encapsulated here; experiment configs stay schema-uniform.
No network downloads, no recursive scanning, no path guessing.
"""

import argparse
import csv
import json
import os
import random
import shutil
from typing import Dict, List, Optional, Tuple


SUPPORTED_DATASETS = ("fracatlas", "btxrd")

# FracAtlas storage layout constants
FRACATLAS_CSV = "dataset.csv"
FRACATLAS_POS_DIR = os.path.join("images", "Fractured")
FRACATLAS_NEG_DIR = os.path.join("images", "Non_fractured")
DEFAULT_FRACATLAS_PROMPT = (
    "Is there a bone fracture visible in this X-ray image? "
    "Answer Yes or No first, then briefly explain."
)

# BTXRD storage layout constants
BTXRD_XLSX = "dataset.xlsx"
BTXRD_IMAGES_DIR = "images"
DEFAULT_BTXRD_PROMPT = (
    "Is there a bone tumor visible in this X-ray image? "
    "Answer Yes or No first, then briefly explain."
)


def is_truthy(val) -> bool:
    return str(val).strip().lower() in ("1", "1.0", "true", "yes")


def write_metadata(output_dir: str, metadata: dict) -> None:
    meta_path = os.path.join(output_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def sample_binary_records(
    records: List[Dict],
    balanced: bool,
    max_samples: Optional[int],
    seed: int,
) -> List[Dict]:
    rng = random.Random(seed)
    pos = [r for r in records if r["label"] == 1]
    neg = [r for r in records if r["label"] == 0]

    if balanced:
        n_each = min(len(pos), len(neg))
        if max_samples is not None and max_samples > 0:
            n_each = min(n_each, max_samples // 2)
        rng.shuffle(pos)
        rng.shuffle(neg)
        selected = pos[:n_each] + neg[:n_each]
        rng.shuffle(selected)
        return selected

    selected = list(records)
    if max_samples is not None and max_samples > 0 and max_samples < len(selected):
        rng.shuffle(selected)
        selected = selected[:max_samples]
    return selected


def stratified_split_records(
    records: List[Dict],
    ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, List[Dict]]:
    """Deterministically split unique records into disjoint stratified train/val/test."""
    train_r, val_r, _ = ratios
    rng = random.Random(seed)
    splits: Dict[str, List[Dict]] = {"train": [], "val": [], "test": []}

    for cls in (1, 0):
        cls_items = [r for r in records if r["label"] == cls]
        rng.shuffle(cls_items)
        n = len(cls_items)
        n_train = int(n * train_r)
        n_val = int(n * val_r)
        if n >= 3:
            n_val = max(1, n_val)
            if n_train + n_val >= n:
                n_train = max(1, n - n_val - 1)
        splits["train"].extend(cls_items[:n_train])
        splits["val"].extend(cls_items[n_train:n_train + n_val])
        splits["test"].extend(cls_items[n_train + n_val:])

    for name in ("train", "val", "test"):
        rng.shuffle(splits[name])
    return splits


def oversample_to_balance(records: List[Dict], seed: int = 42) -> List[Dict]:
    """Oversample minority class in TRAIN ONLY so positive/negative ratio is 1:1."""
    rng = random.Random(seed)
    pos = [r for r in records if r["label"] == 1]
    neg = [r for r in records if r["label"] == 0]
    if not pos or not neg:
        return list(records)
    target = max(len(pos), len(neg))
    pos_bal = pos + rng.choices(pos, k=target - len(pos)) if len(pos) < target else list(pos)
    neg_bal = neg + rng.choices(neg, k=target - len(neg)) if len(neg) < target else list(neg)
    combined = pos_bal + neg_bal
    rng.shuffle(combined)
    return combined


def materialize_image(src_path: str, img_dir: str, img_name: str, copy_images: bool) -> None:
    dst_path = os.path.join(img_dir, img_name)
    if os.path.lexists(dst_path):
        os.remove(dst_path)
    if copy_images:
        shutil.copy2(src_path, dst_path)
    else:
        try:
            os.symlink(os.path.abspath(src_path), dst_path)
        except OSError:
            shutil.copy2(src_path, dst_path)


def write_split_jsonl(
    dataset_name: str,
    split_name: str,
    selected: List[Dict],
    output_dir: str,
    img_dir: str,
    prompt: str,
    copy_images: bool,
) -> Tuple[str, int, int]:
    jsonl_path = os.path.join(output_dir, f"{split_name}.jsonl")
    pos_out = 0
    neg_out = 0
    seen_imgs: Dict[str, str] = {}

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for idx, rec in enumerate(selected):
            src_path = rec["src_path"]
            abs_src = os.path.abspath(src_path)
            if abs_src in seen_imgs:
                img_name = seen_imgs[abs_src]
            else:
                ext = os.path.splitext(src_path)[1].lower() or ".jpg"
                img_name = f"{dataset_name}_{split_name}_{idx:05d}{ext}"
                materialize_image(src_path, img_dir, img_name, copy_images)
                seen_imgs[abs_src] = img_name

            label = rec["label"]
            ans = "Yes" if label == 1 else "No"
            if label == 1:
                pos_out += 1
            else:
                neg_out += 1

            row_out = {
                "question_id": idx,
                "dataset": dataset_name,
                "split": split_name,
                "image": img_name,
                "orig_image": os.path.basename(src_path),
                "text": prompt,
                "answer": ans,
                "answer_type": "CLOSED",
            }
            if "meta" in rec:
                row_out.update(rec["meta"])
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")

    return jsonl_path, pos_out, neg_out


def export_binary_dataset(
    dataset_name: str,
    records: List[Dict],
    input_dir: str,
    output_dir: str,
    split: str,
    prompt: str,
    balanced: bool,
    max_samples: Optional[int],
    seed: int,
    copy_images: bool,
) -> str:
    pos_all = sum(1 for r in records if r["label"] == 1)
    neg_all = len(records) - pos_all
    print(f"Loaded {dataset_name} total: {len(records)} (Positive: {pos_all}, Negative: {neg_all})")

    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    if split == "all":
        splits = stratified_split_records(records, ratios=(0.70, 0.15, 0.15), seed=seed)
        if balanced:
            splits["train"] = oversample_to_balance(splits["train"], seed=seed)
        if max_samples is not None and max_samples > 0:
            splits["train"] = splits["train"][:max_samples]

        split_stats = {}
        for sp_name in ("train", "val", "test"):
            path, pos_n, neg_n = write_split_jsonl(
                dataset_name, sp_name, splits[sp_name], output_dir, img_dir, prompt, copy_images
            )
            split_stats[sp_name] = {
                "path": path,
                "total": len(splits[sp_name]),
                "positive_yes": pos_n,
                "negative_no": neg_n,
            }
            print(f"  [{sp_name:5s}] {len(splits[sp_name]):4d} samples (Yes: {pos_n}, No: {neg_n}) -> {path}")

        write_metadata(output_dir, {
            "dataset": dataset_name,
            "input_dir": input_dir,
            "split": "all",
            "split_ratios": [0.70, 0.15, 0.15],
            "train_oversampled_balanced": balanced,
            "seed": seed,
            "prompt": prompt,
            "splits": split_stats,
        })
        return split_stats["test"]["path"]

    selected = sample_binary_records(records, balanced=balanced, max_samples=max_samples, seed=seed)
    jsonl_path, pos_out, neg_out = write_split_jsonl(
        dataset_name, split, selected, output_dir, img_dir, prompt, copy_images
    )

    write_metadata(output_dir, {
        "dataset": dataset_name,
        "input_dir": input_dir,
        "split": split,
        "total_samples": len(selected),
        "closed_count": len(selected),
        "open_count": 0,
        "positive_yes": pos_out,
        "negative_no": neg_out,
        "balanced": balanced,
        "seed": seed,
        "prompt": prompt,
    })

    print(
        f"Exported {len(selected)} {dataset_name} samples "
        f"(Yes: {pos_out}, No: {neg_out}) -> {jsonl_path}"
    )
    return jsonl_path


def load_fracatlas_records(input_dir: str) -> List[Dict]:
    csv_path = os.path.join(input_dir, FRACATLAS_CSV)
    pos_dir = os.path.join(input_dir, FRACATLAS_POS_DIR)
    neg_dir = os.path.join(input_dir, FRACATLAS_NEG_DIR)

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"FracAtlas CSV not found: {csv_path}")
    if not os.path.isdir(pos_dir):
        raise FileNotFoundError(f"FracAtlas Fractured dir not found: {pos_dir}")
    if not os.path.isdir(neg_dir):
        raise FileNotFoundError(f"FracAtlas Non_fractured dir not found: {neg_dir}")

    records: List[Dict] = []
    missing = 0
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            img_id = row["image_id"].strip()
            label = 1 if is_truthy(row["fractured"]) else 0
            img_path = os.path.join(pos_dir if label == 1 else neg_dir, img_id)
            if not os.path.isfile(img_path):
                missing += 1
                continue
            parts = [p for p in ("hand", "leg", "hip", "shoulder") if is_truthy(row.get(p, 0))]
            records.append({
                "src_path": img_path,
                "label": label,
                "meta": {"body_part": ",".join(parts) if parts else "unknown"},
            })

    if missing:
        print(f"Warning: {missing} FracAtlas image(s) listed in {csv_path} not found on disk.")
    if not records:
        raise RuntimeError(f"No valid FracAtlas records loaded from {csv_path}.")
    return records


def load_btxrd_records(input_dir: str) -> List[Dict]:
    xlsx_path = os.path.join(input_dir, BTXRD_XLSX)
    images_dir = os.path.join(input_dir, BTXRD_IMAGES_DIR)

    if not os.path.isfile(xlsx_path):
        raise FileNotFoundError(f"BTXRD metadata file not found: {xlsx_path}")
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"BTXRD images dir not found: {images_dir}")

    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb.active
    rows_iter = ws.iter_rows(values_only=True)
    headers = [str(h).strip() if h is not None else "" for h in next(rows_iter)]
    col_idx = {name: i for i, name in enumerate(headers)}

    if "image_id" not in col_idx or "tumor" not in col_idx:
        raise KeyError(
            f"BTXRD '{xlsx_path}' must contain 'image_id' and 'tumor' columns. Found: {headers}"
        )

    records: List[Dict] = []
    missing = 0
    for vals in rows_iter:
        raw_id = vals[col_idx["image_id"]]
        if raw_id is None or not str(raw_id).strip():
            continue
        img_id = str(raw_id).strip()
        img_path = os.path.join(images_dir, img_id)
        if not os.path.isfile(img_path):
            missing += 1
            continue

        label = 1 if is_truthy(vals[col_idx["tumor"]]) else 0
        is_malignant = "malignant" in col_idx and is_truthy(vals[col_idx["malignant"]])
        is_benign = "benign" in col_idx and is_truthy(vals[col_idx["benign"]])
        if label == 0:
            tumor_type = "normal"
        elif is_malignant:
            tumor_type = "malignant"
        elif is_benign:
            tumor_type = "benign"
        else:
            tumor_type = "tumor"

        records.append({
            "src_path": img_path,
            "label": label,
            "meta": {"tumor_type": tumor_type},
        })

    wb.close()
    if missing:
        print(f"Warning: {missing} BTXRD image(s) listed in {xlsx_path} not found in {images_dir}.")
    if not records:
        raise RuntimeError(f"No valid BTXRD records loaded from {xlsx_path}.")
    return records


DATASET_REGISTRY = {
    "fracatlas": (load_fracatlas_records, DEFAULT_FRACATLAS_PROMPT),
    "btxrd": (load_btxrd_records, DEFAULT_BTXRD_PROMPT),
}


def main():
    parser = argparse.ArgumentParser(description="Prepare FracAtlas / BTXRD Bone X-ray datasets for LLaVA-Med.")
    parser.add_argument("--config-file", type=str, default=None, help="YAML config file (reads data.* section).")
    parser.add_argument("--dataset", type=str, default=None, choices=SUPPORTED_DATASETS)
    parser.add_argument("--input-dir", type=str, default=None, help="Exact path to the dataset directory.")
    parser.add_argument("--split", type=str, default=None, choices=["train", "val", "test", "all"])
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for JSONL + images/.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on number of samples.")
    parser.add_argument("--balanced", action="store_true", default=None, help="Balance classes (oversample train in split=all).")
    parser.add_argument("--copy-images", action="store_true", help="Copy real image files instead of symlinks.")
    parser.add_argument("--prompt", type=str, default=None, help="Question prompt override.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for sampling/splitting.")
    args = parser.parse_args()

    data_cfg = {}
    if args.config_file:
        import yaml
        with open(args.config_file, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        data_cfg = raw.get("data", raw)

    dataset_name = args.dataset or data_cfg.get("dataset")
    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(f"Dataset must be one of {SUPPORTED_DATASETS} (got: {dataset_name!r}).")

    input_dir = args.input_dir or data_cfg.get("input_dir")
    if not input_dir:
        raise ValueError("Exact dataset directory is required (--input-dir or data.input_dir in YAML).")

    split = args.split or data_cfg.get("split", "test")
    max_samples = args.max_samples if args.max_samples is not None else data_cfg.get("max_samples")
    balanced = args.balanced if args.balanced is not None else bool(data_cfg.get("balanced", False))
    seed = args.seed if args.seed is not None else int(data_cfg.get("seed", 42))

    loader_fn, default_prompt = DATASET_REGISTRY[dataset_name]
    records = loader_fn(input_dir)
    prompt = args.prompt or data_cfg.get("prompt") or default_prompt

    export_binary_dataset(
        dataset_name=dataset_name,
        records=records,
        input_dir=input_dir,
        output_dir=args.output_dir,
        split=split,
        prompt=prompt,
        balanced=balanced,
        max_samples=max_samples,
        seed=seed,
        copy_images=args.copy_images,
    )


if __name__ == "__main__":
    main()
