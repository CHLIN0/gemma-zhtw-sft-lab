#!/usr/bin/env python3
"""
LoRA SFT for Gemma-4-E4B-it on filtered TaiwanChat.

ALTERNATIVE PATH (trl + peft direct). The PRIMARY training path is the Unsloth
notebook at notebooks/sft/gemma4_e4b_zhtw_lora.ipynb — use that unless you have
a reason to bypass Unsloth (e.g., debugging, environment incompatibility).

Differences vs Unsloth notebook:
  - ~1.5-2x slower training, ~50-60% more VRAM
  - Manual LoRA target_modules (attention only) vs Unsloth's all-linear
  - No fused backward kernel patches
  - Identical chat_template / response_template / dataset format

Runs on Linux + RTX 3090 24GB. Not tested on M4 Pro (use mlx-lm.lora separately).

Hyperparams: see plans/gemma4-e4b-heretic-zhtw/05-sft-data-recipe.md "訓練超參數" section.

Usage:
  python scripts/sft/02_train_lora.py \\
      --base-model google/gemma-4-E4B-it \\
      --data-dir data/sft/taiwanchat-filtered \\
      --output-dir checkpoints/gemma4-e4b-zhtw-lora \\
      [--resume]                # resume from latest checkpoint
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTConfig, SFTTrainer


def build_model_and_tokenizer(base_model: str):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",  # avoid flash-attn issues with Gemma-4 sliding
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    return model, tokenizer


def build_lora_config():
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="google/gemma-4-E4B-it")
    parser.add_argument("--data-dir", default="data/sft/taiwanchat-filtered")
    parser.add_argument("--output-dir", default="checkpoints/gemma4-e4b-zhtw-lora")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--per-device-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading model in 4bit: {args.base_model}")
    model, tokenizer = build_model_and_tokenizer(args.base_model)
    model = get_peft_model(model, build_lora_config())
    model.print_trainable_parameters()

    print(f"[2/4] Loading dataset: {args.data_dir}")
    ds = load_from_disk(args.data_dir)
    print(f"     train={len(ds['train']):,}  eval={len(ds['eval']):,}")

    print("[3/4] Building trainer")
    sft_config = SFTConfig(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.per_device_batch,
        per_device_eval_batch_size=args.per_device_batch,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=0.01,
        bf16=True,
        optim="paged_adamw_8bit",
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        load_best_model_at_end=False,
        report_to=["tensorboard"],
        seed=args.seed,
        max_seq_length=args.max_seq_length,
        packing=False,
        dataset_text_field="text",
        # only compute loss on assistant turns — see Gemma chat template structure
        # SFTTrainer with response_template will mask user turns automatically below
    )

    # Mask loss on user turns: SFTTrainer accepts a response_template hint.
    # Gemma-4 actually emits "<|turn>model\n" (NOT <start_of_turn> as in Gemma-3).
    # The string "<start_of_turn>" silently maps to <unk>(id=3) and would not match.
    response_template = "<|turn>model\n"
    from trl import DataCollatorForCompletionOnlyLM

    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"],
        tokenizer=tokenizer,
        data_collator=collator,
    )

    print("[4/4] Training start")
    trainer.train(resume_from_checkpoint=args.resume if args.resume else None)

    print(f"Saving final adapter to {out}/final")
    trainer.save_model(str(out / "final"))
    tokenizer.save_pretrained(str(out / "final"))
    print("Done.")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
