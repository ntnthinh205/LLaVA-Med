#!/usr/bin/env python3
"""Prepare VQA-RAD (from Kaggle Dataset Arrow folder or Hugging Face Hub)
into LLaVA-Med JSONL + RGB images format.

Usage examples:
  # From Kaggle Dataset (saved via save_to_disk):
  python scripts/prepare_datasets.py \
      --dataset vqa_rad \
      --source disk \
      --input-dir /kaggle/input/datasets/nguyentranngocthinh/vqa-rad \
      --output-dir /kaggle/working/vqa_rad

  # Directly from Hugging Face Hub (Colab / rented GPU):
  python scripts/prepare_datasets.py \
      --dataset vqa_rad \
      --source hf \
      --output-dir data_prepared/vqa_rad
"""

import argparse
import json
import os
from typing import Optional


HF_REPOS = {
    "vqa_rad": "flaviagiammarino/vqa-rad",
}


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


def prepare_vqa_rad(source: str, output_dir: str, split: str = "test", input_dir: Optional[str] = None) -> str:
    from datasets import load_dataset, load_from_disk

    if source == "disk":
        if not input_dir:
            raise ValueError("--input-dir is required when --source disk is used.")
        arrow_dir = find_arrow_dir(input_dir)
        print(f"Loading VQA-RAD ({split}) from disk: {arrow_dir}")
        ds = load_from_disk(arrow_dir)[split]
    elif source == "hf":
        repo = HF_REPOS["vqa_rad"]
        print(f"Downloading VQA-RAD ({split}) from Hugging Face: {repo}")
        ds = load_dataset(repo, split=split)
    else:
        raise ValueError(f"Unsupported source: {source}")

    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, f"{split}.jsonl")

    closed_count = 0
    open_count = 0
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for idx, row in enumerate(ds):
            img_name = f"vqarad_{split}_{idx:04d}.jpg"
            img_path = os.path.join(img_dir, img_name)
            row["image"].convert("RGB").save(img_path)

            ans = str(row["answer"]).strip()
            ans_type = "CLOSED" if ans.lower() in ("yes", "no") else "OPEN"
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
        f"Exported {len(ds)} VQA-RAD {split} samples "
        f"(CLOSED: {closed_count}, OPEN: {open_count}) -> {jsonl_path}"
    )
    return jsonl_path


def main():
    parser = argparse.ArgumentParser(description="Prepare Medical VQA datasets for LLaVA-Med.")
    parser.add_argument("--dataset", type=str, default="vqa_rad", choices=list(HF_REPOS.keys()))
    parser.add_argument("--source", type=str, default="hf", choices=["hf", "disk"])
    parser.add_argument("--input-dir", type=str, default=None, help="Path to saved Arrow dataset (--source disk).")
    parser.add_argument("--split", type=str, default="test", choices=["train", "test"])
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for JSONL + images/.")
    args = parser.parse_args()

    if args.dataset == "vqa_rad":
        prepare_vqa_rad(
            source=args.source,
            output_dir=args.output_dir,
            split=args.split,
            input_dir=args.input_dir,
        )


if __name__ == "__main__":
    main()
