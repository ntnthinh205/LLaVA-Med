#!/usr/bin/env python3
"""Prepare Medical VQA & Bone X-ray benchmarks (VQA-RAD, SLAKE-EN, PathVQA, FracAtlas)
into standardized LLaVA-Med JSONL + RGB images format.

Usage examples:
  # FracAtlas from Kaggle Input (auto-detects dataset.csv or Fractured/Non_fractured folders):
  python3 scripts/prepare_datasets.py \
      --dataset fracatlas --source disk \
      --input-dir /kaggle/input/fracatlas \
      --output-dir /kaggle/working/fracatlas

  # FracAtlas balanced subset (e.g. 200 fractured + 200 normal = 400 images for fast zero-shot test):
  python3 scripts/prepare_datasets.py \
      --dataset fracatlas --source disk \
      --input-dir /kaggle/input/fracatlas \
      --output-dir /kaggle/working/fracatlas \
      --balanced --max-samples 400

  # VQA-RAD / SLAKE / PathVQA from Hugging Face or Kaggle Arrow disk:
  python3 scripts/prepare_datasets.py --dataset vqa_rad --source hf --output-dir /kaggle/working/vqa_rad
"""

import argparse
import csv
import glob
import json
import os
import random
import shutil
from typing import Dict, List, Optional, Tuple


HF_REPOS = {
    "vqa_rad": "flaviagiammarino/vqa-rad",
    "slake": "mdwiratathya/SLAKE-vqa-english",
    "pathvqa": "flaviagiammarino/path-vqa",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

DEFAULT_FRACATLAS_PROMPT = (
    "Is there a bone fracture visible in this X-ray image? "
    "Answer Yes or No first, then briefly explain."
)


def find_arrow_dir(base_dir: str) -> str:
    """Locate the directory containing dataset_dict.json (handles nested Kaggle folders)."""
    if os.path.exists(os.path.join(base_dir, "dataset_dict.json")):
        return base_dir
    for entry in sorted(os.listdir(base_dir)):
        candidate = os.path.join(base_dir, entry)
        if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "dataset_dict.json")):
            return candidate
    raise FileNotFoundError(
        f"Could not find 'dataset_dict.json' inside '{base_dir}' or its immediate subdirectories."
    )


def infer_answer_type(row: dict, ans: str) -> str:
    raw = str(row.get("answer_type", "")).strip().upper()
    if raw in ("CLOSED", "OPEN"):
        return raw
    return "CLOSED" if ans.lower() in ("yes", "no") else "OPEN"


def index_images(root_dir: str) -> Dict[str, str]:
    """Recursively index image files under root_dir by filename (and lowercase stem)."""
    index: Dict[str, str] = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in sorted(filenames):
            ext = os.path.splitext(fname)[1].lower()
            if ext in IMAGE_EXTS:
                full_path = os.path.join(dirpath, fname)
                index[fname] = full_path
                index[fname.lower()] = full_path
    return index


def find_file_recursive(root_dir: str, target_name: str) -> Optional[str]:
    target_lower = target_name.lower()
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower() == target_lower:
                return os.path.join(dirpath, fname)
    return None


def collect_fracatlas_records(input_dir: str) -> List[Tuple[str, int, str]]:
    """Return list of (image_abs_path, fractured_label_0_or_1, body_part)."""
    records: List[Tuple[str, int, str]] = []
    csv_path = find_file_recursive(input_dir, "dataset.csv")

    if csv_path:
        print(f"Found FracAtlas metadata CSV: {csv_path}")
        img_index = index_images(input_dir)
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = (row.get("image_id") or row.get("image") or "").strip()
                if not img_id:
                    continue
                img_path = img_index.get(img_id) or img_index.get(img_id.lower())
                if not img_path:
                    continue
                frac_raw = str(row.get("fractured", "0")).strip().lower()
                label = 1 if frac_raw in ("1", "true", "yes") else 0

                parts = [
                    p for p in ("hand", "leg", "hip", "shoulder")
                    if str(row.get(p, "0")).strip().lower() in ("1", "true", "yes")
                ]
                body_part = ",".join(parts) if parts else "unknown"
                records.append((img_path, label, body_part))
        if records:
            return records

    # Fallback: infer labels from folder names (e.g., Fractured/ vs Non_fractured/)
    print("No usable dataset.csv found -> inferring FracAtlas labels from folder names...")
    for dirpath, _, filenames in os.walk(input_dir):
        folder_lower = os.path.basename(dirpath).lower()
        is_neg = any(tok in folder_lower for tok in ("non_fractur", "non-fractur", "not_fractur", "not fractur", "normal"))
        is_pos = ("fractur" in folder_lower) and not is_neg
        if not (is_pos or is_neg):
            continue
        label = 1 if is_pos else 0
        for fname in sorted(filenames):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                records.append((os.path.join(dirpath, fname), label, "unknown"))

    if not records:
        raise FileNotFoundError(
            f"Could not find FracAtlas images/labels under '{input_dir}'. "
            "Expected 'dataset.csv' or 'Fractured/' & 'Non_fractured/' folders."
        )
    return records


def prepare_fracatlas(
    input_dir: str,
    output_dir: str,
    prompt: str = DEFAULT_FRACATLAS_PROMPT,
    balanced: bool = False,
    max_samples: Optional[int] = None,
    seed: int = 42,
    copy_images: bool = False,
) -> str:
    records = collect_fracatlas_records(input_dir)
    rng = random.Random(seed)

    pos = [r for r in records if r[1] == 1]
    neg = [r for r in records if r[1] == 0]
    print(f"Discovered FracAtlas total: {len(records)} (Fractured: {len(pos)}, Non-fractured: {len(neg)})")

    if balanced:
        n_each = min(len(pos), len(neg))
        if max_samples is not None and max_samples > 0:
            n_each = min(n_each, max_samples // 2)
        rng.shuffle(pos)
        rng.shuffle(neg)
        selected = pos[:n_each] + neg[:n_each]
        rng.shuffle(selected)
    else:
        selected = list(records)
        if max_samples is not None and max_samples > 0 and max_samples < len(selected):
            rng.shuffle(selected)
            selected = selected[:max_samples]

    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, "test.jsonl")

    pos_out = 0
    neg_out = 0
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for idx, (src_path, label, body_part) in enumerate(selected):
            ext = os.path.splitext(src_path)[1].lower() or ".jpg"
            img_name = f"fracatlas_{idx:05d}{ext}"
            dst_path = os.path.join(img_dir, img_name)
            # Symlink when possible (fast, zero extra disk), fallback to copy
            if os.path.lexists(dst_path):
                os.remove(dst_path)
            if copy_images:
                shutil.copy2(src_path, dst_path)
            else:
                try:
                    os.symlink(os.path.abspath(src_path), dst_path)
                except OSError:
                    shutil.copy2(src_path, dst_path)

            ans = "Yes" if label == 1 else "No"
            if label == 1:
                pos_out += 1
            else:
                neg_out += 1

            record = {
                "question_id": idx,
                "image": img_name,
                "orig_image": os.path.basename(src_path),
                "body_part": body_part,
                "text": prompt,
                "answer": ans,
                "answer_type": "CLOSED",
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"Exported {len(selected)} FracAtlas samples "
        f"(Fractured/Yes: {pos_out}, Non-fractured/No: {neg_out}) -> {jsonl_path}"
    )
    return jsonl_path


def prepare_hf_or_arrow_dataset(
    dataset_name: str,
    source: str,
    output_dir: str,
    split: str = "test",
    input_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> str:
    from datasets import load_dataset, load_from_disk

    if source == "disk":
        if not input_dir:
            raise ValueError("--input-dir is required when --source disk is used.")
        arrow_dir = find_arrow_dir(input_dir)
        print(f"Loading {dataset_name} ({split}) from disk: {arrow_dir}")
        ds = load_from_disk(arrow_dir)[split]
    elif source == "hf":
        repo = HF_REPOS[dataset_name]
        print(f"Downloading {dataset_name} ({split}) from Hugging Face: {repo}")
        ds = load_dataset(repo, split=split)
    else:
        raise ValueError(f"Unsupported source: {source}")

    if dataset_name == "slake" and "q_lang" in ds.column_names:
        ds = ds.filter(lambda x: str(x.get("q_lang", "en")).lower() == "en")

    if max_samples is not None and max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))

    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, f"{split}.jsonl")

    closed_count = 0
    open_count = 0
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for idx, row in enumerate(ds):
            img_name = f"{dataset_name}_{split}_{idx:05d}.jpg"
            img_path = os.path.join(img_dir, img_name)
            row["image"].convert("RGB").save(img_path)

            ans = str(row["answer"]).strip()
            ans_type = infer_answer_type(row, ans)
            if ans_type == "CLOSED":
                closed_count += 1
            else:
                open_count += 1

            record = {
                "question_id": idx,
                "image": img_name,
                "text": str(row["question"]).strip(),
                "answer": ans,
                "answer_type": ans_type,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"Exported {len(ds)} {dataset_name} {split} samples "
        f"(CLOSED: {closed_count}, OPEN: {open_count}) -> {jsonl_path}"
    )
    return jsonl_path


def find_kaggle_input_dir(keyword: str) -> Optional[str]:
    """Auto-locate a mounted Kaggle dataset folder matching keyword."""
    if not keyword:
        return None
    for root in ("/kaggle/input", "/kaggle/input/datasets"):
        if not os.path.exists(root):
            continue
        for match in sorted(glob.glob(os.path.join(root, "**", f"*{keyword}*"), recursive=True)):
            if os.path.isdir(match):
                return match
    return None


def main():
    parser = argparse.ArgumentParser(description="Prepare Medical VQA & Bone X-ray benchmarks for LLaVA-Med.")
    parser.add_argument("--config-file", type=str, default=None, help="YAML config file (reads data.* section).")
    parser.add_argument("--dataset", type=str, default=None, choices=list(HF_REPOS.keys()) + ["fracatlas"])
    parser.add_argument("--source", type=str, default=None, choices=["hf", "disk", "auto"])
    parser.add_argument("--input-dir", type=str, default=None, help="Path to Kaggle Input dataset (--source disk).")
    parser.add_argument("--split", type=str, default=None, choices=["train", "validation", "test"])
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for JSONL + images/.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on number of samples.")
    parser.add_argument("--balanced", action="store_true", default=None, help="(FracAtlas) Sample 50/50 fractured vs non-fractured.")
    parser.add_argument("--copy-images", action="store_true", help="(FracAtlas) Copy real image files instead of symlinks.")
    parser.add_argument("--prompt", type=str, default=None, help="(FracAtlas) Zero-shot question prompt.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for sampling.")
    args = parser.parse_args()

    data_cfg = {}
    if args.config_file:
        import yaml
        with open(args.config_file, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        data_cfg = raw.get("data", raw)

    dataset_name = args.dataset or data_cfg.get("dataset", "vqa_rad")
    split = args.split or data_cfg.get("split", "test")
    max_samples = args.max_samples if args.max_samples is not None else data_cfg.get("max_samples")
    balanced = args.balanced if args.balanced is not None else bool(data_cfg.get("balanced", False))
    prompt = args.prompt or data_cfg.get("prompt", DEFAULT_FRACATLAS_PROMPT)
    seed = args.seed if args.seed is not None else int(data_cfg.get("seed", 42))

    input_dir = args.input_dir or data_cfg.get("input_dir")
    if not input_dir:
        keyword = data_cfg.get("input_keyword") or dataset_name.replace("_", "-")
        input_dir = find_kaggle_input_dir(keyword) or find_kaggle_input_dir(dataset_name)

    source = args.source or ("disk" if input_dir else "hf")
    if source == "auto":
        source = "disk" if input_dir else "hf"

    if dataset_name == "fracatlas":
        if not input_dir:
            raise ValueError(
                "Could not locate FracAtlas input directory. "
                "Attach a FracAtlas dataset via Kaggle 'Add Input' or pass --input-dir."
            )
        prepare_fracatlas(
            input_dir=input_dir,
            output_dir=args.output_dir,
            prompt=prompt,
            balanced=balanced,
            max_samples=max_samples,
            seed=seed,
            copy_images=args.copy_images,
        )
    else:
        prepare_hf_or_arrow_dataset(
            dataset_name=dataset_name,
            source=source,
            output_dir=args.output_dir,
            split=split,
            input_dir=input_dir,
            max_samples=max_samples,
        )


if __name__ == "__main__":
    main()
