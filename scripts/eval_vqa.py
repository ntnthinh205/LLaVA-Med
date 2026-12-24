#!/usr/bin/env python3
"""Evaluate LLaVA-Med VQA predictions (Closed Accuracy & Open Recall/F1).

Matches the standard LLaVA-Med paper evaluation protocol for Medical VQA
benchmarks (VQA-RAD, SLAKE, PathVQA):
  - Closed-ended questions (yes/no): Accuracy
  - Open-ended questions: Token Recall (and Token F1 / Exact Match)
"""

import argparse
import json
import os
import re
import string
from collections import Counter
from typing import Dict, List, Optional


CONTRACTION_MAP = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldnt": "couldn't",
    "didnt": "didn't", "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't",
    "hasnt": "hasn't", "havent": "haven't", "isnt": "isn't", "shouldnt": "shouldn't",
    "wasnt": "wasn't", "werent": "weren't", "wont": "won't", "wouldnt": "wouldn't",
}
ARTICLES = {"a", "an", "the"}


def normalize_text(text: str) -> str:
    text = str(text).lower().strip()
    text = text.replace("\n", " ").replace("\t", " ")
    text = re.sub(r"[%s]" % re.escape(string.punctuation), " ", text)
    tokens = [CONTRACTION_MAP.get(tok, tok) for tok in text.split()]
    tokens = [tok for tok in tokens if tok not in ARTICLES]
    return " ".join(tokens)


def tokenize(text: str) -> List[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


def extract_yes_no(pred: str) -> Optional[str]:
    tokens = tokenize(pred)
    if not tokens:
        return None
    if tokens[0] in ("yes", "no"):
        return tokens[0]
    has_yes = "yes" in tokens
    has_no = "no" in tokens
    if has_yes and not has_no:
        return "yes"
    if has_no and not has_yes:
        return "no"
    return None


def compute_token_recall_f1(pred: str, gt: str) -> Dict[str, float]:
    pred_tokens = tokenize(pred)
    gt_tokens = tokenize(gt)
    if not gt_tokens:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0}
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0}
    recall = num_same / len(gt_tokens)
    precision = num_same / len(pred_tokens) if pred_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"recall": recall, "precision": precision, "f1": f1}


def load_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_gt_answer(item: dict) -> str:
    for key in ("answer", "gt_answer", "ground_truth", "label", "gpt4_answer"):
        if key in item and item[key] is not None:
            return str(item[key])
    raise KeyError(f"No ground-truth answer key found in item: {list(item.keys())}")


def infer_answer_type(item: dict, gt_answer: str) -> str:
    raw_type = str(item.get("answer_type", "")).strip().upper()
    if raw_type in ("CLOSED", "OPEN"):
        return raw_type
    return "CLOSED" if normalize_text(gt_answer) in ("yes", "no") else "OPEN"


def evaluate(
    gt_file: str,
    answers_file: str,
    output_file: Optional[str] = None,
    wandb_project: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
    config_file: Optional[str] = None,
    image_folder: Optional[str] = None,
    wandb_max_samples: int = 50,
) -> dict:
    gt_items = load_jsonl(gt_file)
    pred_items = load_jsonl(answers_file)
    pred_map = {str(p["question_id"]): str(p.get("text", "")) for p in pred_items}

    closed_correct = 0
    closed_total = 0
    yn_tp = yn_tn = yn_fp = yn_fn = yn_unparsed = 0
    open_recalls: List[float] = []
    open_f1s: List[float] = []
    open_em = 0
    missing = 0
    sample_rows: List[dict] = []

    for item in gt_items:
        qid = str(item["question_id"])
        if qid not in pred_map:
            missing += 1
            continue

        gt_answer = get_gt_answer(item)
        pred_answer = pred_map[qid]
        ans_type = infer_answer_type(item, gt_answer)
        score_val = 0.0

        if ans_type == "CLOSED":
            closed_total += 1
            gt_norm = normalize_text(gt_answer)
            if gt_norm in ("yes", "no"):
                pred_yn = extract_yes_no(pred_answer)
                if pred_yn == gt_norm:
                    closed_correct += 1
                    score_val = 1.0
                if pred_yn is None:
                    yn_unparsed += 1
                elif gt_norm == "yes" and pred_yn == "yes":
                    yn_tp += 1
                elif gt_norm == "no" and pred_yn == "no":
                    yn_tn += 1
                elif gt_norm == "no" and pred_yn == "yes":
                    yn_fp += 1
                elif gt_norm == "yes" and pred_yn == "no":
                    yn_fn += 1
            else:
                if gt_norm and gt_norm in normalize_text(pred_answer):
                    closed_correct += 1
                    score_val = 1.0
        else:
            scores = compute_token_recall_f1(pred_answer, gt_answer)
            open_recalls.append(scores["recall"])
            open_f1s.append(scores["f1"])
            score_val = round(scores["recall"], 4)
            if normalize_text(pred_answer) == normalize_text(gt_answer):
                open_em += 1

        if len(sample_rows) < wandb_max_samples:
            sample_rows.append({
                "question_id": qid,
                "image": item.get("image", ""),
                "type": ans_type,
                "question": item.get("text", ""),
                "ground_truth": gt_answer,
                "prediction": pred_answer,
                "score": score_val,
            })

    open_total = len(open_recalls)
    yn_total = yn_tp + yn_tn + yn_fp + yn_fn + yn_unparsed
    sensitivity = (100.0 * yn_tp / (yn_tp + yn_fn)) if (yn_tp + yn_fn) > 0 else None
    specificity = (100.0 * yn_tn / (yn_tn + yn_fp)) if (yn_tn + yn_fp) > 0 else None
    precision = (100.0 * yn_tp / (yn_tp + yn_fp)) if (yn_tp + yn_fp) > 0 else None
    binary_f1 = (
        (2 * precision * sensitivity / (precision + sensitivity))
        if (precision is not None and sensitivity is not None and (precision + sensitivity) > 0)
        else None
    )

    metrics = {
        "total_gt": len(gt_items),
        "total_evaluated": closed_total + open_total,
        "missing_predictions": missing,
        "closed_total": closed_total,
        "closed_accuracy": round(100.0 * closed_correct / closed_total, 2) if closed_total else None,
        "open_total": open_total,
        "open_recall": round(100.0 * sum(open_recalls) / open_total, 2) if open_total else None,
        "open_f1": round(100.0 * sum(open_f1s) / open_total, 2) if open_total else None,
        "open_exact_match": round(100.0 * open_em / open_total, 2) if open_total else None,
    }
    if yn_total > 0:
        metrics.update({
            "yes_no_tp": yn_tp,
            "yes_no_tn": yn_tn,
            "yes_no_fp": yn_fp,
            "yes_no_fn": yn_fn,
            "yes_no_unparsed": yn_unparsed,
            "sensitivity_recall": round(sensitivity, 2) if sensitivity is not None else None,
            "specificity": round(specificity, 2) if specificity is not None else None,
            "precision": round(precision, 2) if precision is not None else None,
            "binary_f1": round(binary_f1, 2) if binary_f1 is not None else None,
        })

    print(json.dumps(metrics, indent=2))

    if output_file:
        out_dir = os.path.dirname(output_file)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved metrics to {output_file}")

    if wandb_project:
        log_to_wandb(
            project=wandb_project,
            run_name=wandb_run_name,
            metrics=metrics,
            sample_rows=sample_rows,
            config_file=config_file,
            image_folder=image_folder,
        )

    return metrics


def log_to_wandb(
    project: str,
    run_name: Optional[str],
    metrics: dict,
    sample_rows: List[dict],
    config_file: Optional[str] = None,
    image_folder: Optional[str] = None,
):
    import wandb
    from PIL import ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    config = {}
    if config_file and os.path.exists(config_file):
        with open(config_file, "r", encoding="utf-8") as f:
            if config_file.endswith((".yaml", ".yml")):
                import yaml
                config = yaml.safe_load(f) or {}
            else:
                config = json.load(f)

    run = wandb.init(project=project, name=run_name, config=config)
    wandb.log({k: v for k, v in metrics.items() if v is not None})

    columns = ["question_id", "image", "type", "question", "ground_truth", "prediction", "score"]
    table = wandb.Table(columns=columns)
    for row in sample_rows:
        img_cell = row["image"]
        if image_folder and row["image"]:
            img_path = os.path.join(image_folder, row["image"])
            if os.path.exists(img_path):
                img_cell = wandb.Image(img_path)
        table.add_data(
            row["question_id"],
            img_cell,
            row["type"],
            row["question"],
            row["ground_truth"],
            row["prediction"],
            row["score"],
        )

    wandb.log({"predictions_sample": table})
    run.finish()
    print(f"Logged metrics and {len(sample_rows)} sample predictions to W&B project '{project}'.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLaVA-Med VQA predictions.")
    parser.add_argument("--gt-file", type=str, required=True, help="Ground-truth JSONL file.")
    parser.add_argument("--answers-file", type=str, required=True, help="Model answers JSONL file.")
    parser.add_argument("--output-file", type=str, default=None, help="Optional path to save metrics JSON.")
    parser.add_argument("--wandb-project", type=str, default=None, help="W&B project name to log metrics & samples.")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Optional W&B run name.")
    parser.add_argument("--config-file", type=str, default=None, help="Optional config.json to log to W&B.")
    parser.add_argument("--image-folder", type=str, default=None, help="Optional image folder to log images to W&B.")
    parser.add_argument("--wandb-max-samples", type=int, default=50, help="Max rows logged in W&B sample table.")
    args = parser.parse_args()
    evaluate(
        gt_file=args.gt_file,
        answers_file=args.answers_file,
        output_file=args.output_file,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        config_file=args.config_file,
        image_folder=args.image_folder,
        wandb_max_samples=args.wandb_max_samples,
    )


if __name__ == "__main__":
    main()
