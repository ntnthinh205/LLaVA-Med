#!/usr/bin/env python3
"""QLoRA / LoRA fine-tuning script for LLaVA-Med v1.5 on Bone X-ray datasets (FracAtlas, BTXRD).

Trains LoRA adapters on Mistral-7B + optionally unfreezes mm_projector while keeping
CLIP Vision Tower frozen. Designed to fit cleanly on 1x 16GB T4 (4-bit QLoRA) or
>=24GB GPUs (L4 / A100 / RTX 3090 / 4090).

Saves best checkpoint (lowest val_loss) containing:
  - adapter_config.json & adapter_model.bin (PEFT LoRA weights)
  - mm_projector.bin (FP16 fine-tuned projector weights, when tune_mm_projector=True)
  - train_summary.json
"""

import argparse
import json
import math
import os
import random
from typing import Dict, List, Optional

import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from llava.constants import (
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
)
from llava.conversation import conv_templates
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model

ImageFile.LOAD_TRUNCATED_IMAGES = True


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BoneXrayVQADataset(Dataset):
    """PyTorch Dataset reading standardized LLaVA-Med JSONL + images/ for supervised fine-tuning."""

    def __init__(
        self,
        jsonl_path: str,
        image_folder: str,
        tokenizer,
        image_processor,
        model_config,
        conv_mode: str = "mistral_instruct",
    ):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.samples = [json.loads(line) for line in f if line.strip()]
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        self.conv_mode = conv_mode

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.samples[idx]
        img_path = os.path.join(self.image_folder, item["image"])
        image = Image.open(img_path).convert("RGB")
        image_tensor = process_images([image], self.image_processor, self.model_config)[0]

        qs = item["text"].replace(DEFAULT_IMAGE_TOKEN, "").strip()
        if getattr(self.model_config, "mm_use_im_start_end", False):
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt_str = conv.get_prompt()

        prompt_ids = tokenizer_image_token(
            prompt_str, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        )

        answer_text = str(item["answer"]).strip()
        answer_toks = self.tokenizer(answer_text, add_special_tokens=False).input_ids + [
            self.tokenizer.eos_token_id
        ]
        answer_ids = torch.tensor(answer_toks, dtype=torch.long)

        input_ids = torch.cat([prompt_ids, answer_ids], dim=0)
        labels = torch.cat([torch.full_like(prompt_ids, IGNORE_INDEX), answer_ids], dim=0)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "image": image_tensor,
        }


class BoneXrayCollator:
    """Right-pads input_ids and labels inside a batch and stacks image tensors."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(x["input_ids"].shape[0] for x in batch)
        input_ids_list = []
        labels_list = []
        attn_masks = []
        images = torch.stack([x["image"] for x in batch], dim=0)

        for x in batch:
            seq_len = x["input_ids"].shape[0]
            pad_len = max_len - seq_len
            if pad_len > 0:
                ids = torch.cat([x["input_ids"], torch.full((pad_len,), self.pad_token_id, dtype=torch.long)])
                lbs = torch.cat([x["labels"], torch.full((pad_len,), IGNORE_INDEX, dtype=torch.long)])
                mask = torch.cat([torch.ones(seq_len, dtype=torch.bool), torch.zeros(pad_len, dtype=torch.bool)])
            else:
                ids = x["input_ids"]
                lbs = x["labels"]
                mask = torch.ones(seq_len, dtype=torch.bool)
            input_ids_list.append(ids)
            labels_list.append(lbs)
            attn_masks.append(mask)

        return {
            "input_ids": torch.stack(input_ids_list, dim=0),
            "labels": torch.stack(labels_list, dim=0),
            "attention_mask": torch.stack(attn_masks, dim=0),
            "images": images,
        }


def save_lora_checkpoint(model, save_dir: str, tune_mm_projector: bool) -> None:
    os.makedirs(save_dir, exist_ok=True)
    model.save_pretrained(save_dir)
    if tune_mm_projector:
        base_mm = model.get_base_model().model.mm_projector
        proj_state = {k: v.detach().to("cpu", dtype=torch.float16) for k, v in base_mm.state_dict().items()}
        torch.save(proj_state, os.path.join(save_dir, "mm_projector.bin"))


@torch.no_grad()
def evaluate_loss(model, val_loader: DataLoader, device: torch.device, amp_dtype: torch.dtype) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        images = batch["images"].to(device=device, dtype=torch.float16)

        with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=amp_dtype):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                images=images,
                use_cache=False,
            )
        total_loss += float(outputs.loss.item())
        total_batches += 1
    model.train()
    return total_loss / max(1, total_batches)


def train(
    train_jsonl: str,
    val_jsonl: Optional[str],
    image_folder: str,
    output_dir: str,
    model_path: str = "microsoft/llava-med-v1.5-mistral-7b",
    conv_mode: str = "mistral_instruct",
    quant: str = "auto",
    epochs: int = 3,
    batch_size: int = 2,
    grad_accum: int = 8,
    lr: float = 2e-4,
    mm_projector_lr: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.03,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    tune_mm_projector: bool = True,
    num_workers: int = 2,
    seed: int = 42,
    wandb_project: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
    full_config: Optional[dict] = None,
) -> dict:
    from peft import LoraConfig, get_peft_model

    set_all_seeds(seed)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if quant == "auto" and device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        use_4bit = vram_gb < 20.0
    else:
        use_4bit = quant == "4bit"

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16

    print(
        f"Loading {model_path} | 4-bit QLoRA: {use_4bit} | AMP: {amp_dtype} | "
        f"GradScaler: {use_scaler} | Device: {device}"
    )

    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path=model_path,
        model_base=None,
        model_name=model_name,
        load_4bit=use_4bit,
        load_8bit=False,
        device_map={"": 0} if device.type == "cuda" else {"": "cpu"},
        device=str(device),
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    for p in model.parameters():
        p.requires_grad = False

    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Keep all trainable master weights in FP32 so FP16 GradScaler works cleanly on T4
    lora_params = []
    for _, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)
            lora_params.append(p)

    proj_params = []
    if tune_mm_projector:
        mm_proj = model.get_base_model().model.mm_projector
        mm_proj.to(device=device, dtype=torch.float32)
        for p in mm_proj.parameters():
            p.requires_grad = True
            proj_params.append(p)

    trainable_n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_n = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable_n:,} / {total_n:,} ({100.0 * trainable_n / total_n:.2f}%)")

    train_ds = BoneXrayVQADataset(train_jsonl, image_folder, tokenizer, image_processor, model.config, conv_mode)
    collator = BoneXrayCollator(pad_token_id=tokenizer.pad_token_id)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collator,
    )

    val_loader = None
    if val_jsonl and os.path.isfile(val_jsonl):
        val_ds = BoneXrayVQADataset(val_jsonl, image_folder, tokenizer, image_processor, model.config, conv_mode)
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collator,
        )

    param_groups = [{"params": lora_params, "lr": lr, "weight_decay": weight_decay}]
    if proj_params:
        param_groups.append({"params": proj_params, "lr": mm_projector_lr, "weight_decay": weight_decay})

    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.PagedAdamW8bit(param_groups) if use_4bit else torch.optim.AdamW(param_groups)
    except Exception:
        optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    wandb_run = None
    if wandb_project:
        import wandb
        wandb_run = wandb.init(project=wandb_project, name=wandb_run_name, config=full_config or {})

    best_val_loss = float("inf")
    best_dir = os.path.join(output_dir, "best")
    global_step = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        accum_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")

        for step, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            images = batch["images"].to(device=device, dtype=torch.float16)

            with torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=amp_dtype):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    images=images,
                    use_cache=False,
                )
                loss = outputs.loss / grad_accum

            scaler.scale(loss).backward()
            accum_loss += float(loss.item())
            running_loss += float(outputs.loss.item())

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params + proj_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                cur_lr = scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{accum_loss:.4f}", lr=f"{cur_lr:.2e}")
                if wandb_run is not None:
                    import wandb
                    wandb.log({"train/loss": accum_loss, "train/lr": cur_lr, "train/step": global_step})
                accum_loss = 0.0

        epoch_train_loss = running_loss / max(1, len(train_loader))
        epoch_val_loss = evaluate_loss(model, val_loader, device, amp_dtype) if val_loader else epoch_train_loss
        print(f"[Epoch {epoch}/{epochs}] train_loss={epoch_train_loss:.4f} | val_loss={epoch_val_loss:.4f}")

        if wandb_run is not None:
            import wandb
            wandb.log({
                "epoch": epoch,
                "train/epoch_loss": epoch_train_loss,
                "val/loss": epoch_val_loss,
            })

        history.append({"epoch": epoch, "train_loss": round(epoch_train_loss, 5), "val_loss": round(epoch_val_loss, 5)})

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            save_lora_checkpoint(model, best_dir, tune_mm_projector)
            print(f"  -> Saved new best checkpoint to {best_dir} (val_loss={best_val_loss:.4f})")

    last_dir = os.path.join(output_dir, "last")
    save_lora_checkpoint(model, last_dir, tune_mm_projector)

    summary = {
        "best_val_loss": round(best_val_loss, 5),
        "best_checkpoint": best_dir,
        "last_checkpoint": last_dir,
        "trainable_params": trainable_n,
        "total_params": total_n,
        "epochs": epochs,
        "history": history,
    }
    with open(os.path.join(output_dir, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if wandb_run is not None:
        wandb_run.finish()

    print(f"Training complete! Best checkpoint: {best_dir} (val_loss={best_val_loss:.4f})")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Fine-tune LLaVA-Med v1.5 with QLoRA/LoRA on Bone X-ray data.")
    parser.add_argument("--config-file", type=str, required=True, help="YAML config file (with train: section).")
    parser.add_argument("--train-file", type=str, required=True, help="Path to prepared train.jsonl.")
    parser.add_argument("--val-file", type=str, default=None, help="Path to prepared val.jsonl.")
    parser.add_argument("--image-folder", type=str, required=True, help="Path to prepared images/ directory.")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to save LoRA checkpoints.")
    parser.add_argument("--wandb-project", type=str, default=None, help="Optional W&B project name.")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Optional W&B run name.")
    args = parser.parse_args()

    import yaml

    with open(args.config_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    mcfg = cfg.get("model", {})
    tcfg = cfg.get("train", {})
    dcfg = cfg.get("data", {})

    train(
        train_jsonl=args.train_file,
        val_jsonl=args.val_file,
        image_folder=args.image_folder,
        output_dir=args.output_dir,
        model_path=mcfg.get("model_path", "microsoft/llava-med-v1.5-mistral-7b"),
        conv_mode=mcfg.get("conv_mode", "mistral_instruct"),
        quant=mcfg.get("quant", "auto"),
        epochs=int(tcfg.get("epochs", 3)),
        batch_size=int(tcfg.get("batch_size", 2)),
        grad_accum=int(tcfg.get("grad_accum", 8)),
        lr=float(tcfg.get("lr", 2e-4)),
        mm_projector_lr=float(tcfg.get("mm_projector_lr", 2e-5)),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
        warmup_ratio=float(tcfg.get("warmup_ratio", 0.03)),
        lora_r=int(tcfg.get("lora_r", 16)),
        lora_alpha=int(tcfg.get("lora_alpha", 32)),
        lora_dropout=float(tcfg.get("lora_dropout", 0.05)),
        tune_mm_projector=bool(tcfg.get("tune_mm_projector", True)),
        num_workers=int(tcfg.get("num_workers", 2)),
        seed=int(dcfg.get("seed", 42)),
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        full_config=cfg,
    )


if __name__ == "__main__":
    main()
