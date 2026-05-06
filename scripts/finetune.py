"""
QLoRA fine-tuning of Llama3-OpenBioLLM-8B on MedSynth ICD-10 coding task.

Target hardware: Google Colab T4 (15 GB VRAM) or any A10G/A100.
Aggressive checkpointing (every 100 steps) guards against Colab disconnects.

Usage:
  python scripts/finetune.py \
      --train-file dataset/train.jsonl \
      --eval-file  dataset/eval.jsonl \
      --output-dir finetuned-model \
      --checkpoint-dir checkpoints

After training the script merges LoRA weights into the base model and
saves the merged model to --output-dir.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Defaults (mirror config.py values; finetune runs standalone) ─────────────
BASE_MODEL = "aaditya/Llama3-OpenBioLLM-8B"
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
EPOCHS = 3
BATCH_SIZE = 4
GRAD_ACCUM = 4
LR = 2e-4
MAX_SEQ_LEN = 1024
CHECKPOINT_STEPS = 100

INSTRUCTION_TEMPLATE = (
    "### Instruction:\n"
    "Given the following clinical note, identify the correct ICD-10 code.\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)


# ── Dataset ───────────────────────────────────────────────────────────────────


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def format_prompt(example: dict) -> str:
    return INSTRUCTION_TEMPLATE.format(
        input=example["input"].strip(),
        output=example["output"].strip(),
    )


# ── BitsAndBytes 4-bit quantization config ────────────────────────────────────


def get_bnb_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,   # nested quantization saves ~0.4 GB
    )


# ── LoRA config ───────────────────────────────────────────────────────────────


def get_lora_config():
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


# ── Main ──────────────────────────────────────────────────────────────────────


def main(
    train_file: str,
    eval_file: str,
    output_dir: str,
    checkpoint_dir: str,
    resume_from: Optional[str] = None,
    hf_token: Optional[str] = None,
) -> None:
    import torch
    from datasets import Dataset
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        TrainingArguments,
    )
    from trl import SFTTrainer

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # ── Load tokenizer ────────────────────────────────────────────────────────
    logger.info("Loading tokenizer from %s", BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        token=hf_token or os.getenv("HF_TOKEN"),
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Load model in 4-bit ───────────────────────────────────────────────────
    logger.info("Loading base model in 4-bit quantization…")
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=get_bnb_config(),
        device_map="auto",
        token=hf_token or os.getenv("HF_TOKEN"),
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    # Prepare for k-bit training (casts LayerNorm to fp32, enables grad checkpointing)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    # ── Apply LoRA ────────────────────────────────────────────────────────────
    logger.info("Applying LoRA (r=%d, alpha=%d)…", LORA_R, LORA_ALPHA)
    model = get_peft_model(model, get_lora_config())
    model.print_trainable_parameters()

    # ── Datasets ──────────────────────────────────────────────────────────────
    logger.info("Loading training data from %s", train_file)
    train_raw = load_jsonl(train_file)
    eval_raw = load_jsonl(eval_file)

    train_ds = Dataset.from_list([{"text": format_prompt(ex)} for ex in train_raw])
    eval_ds = Dataset.from_list([{"text": format_prompt(ex)} for ex in eval_raw])

    logger.info("Train: %d  |  Eval: %d", len(train_ds), len(eval_ds))

    # ── Training arguments ────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=checkpoint_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        weight_decay=0.001,
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=CHECKPOINT_STEPS,
        save_strategy="steps",
        save_steps=CHECKPOINT_STEPS,
        save_total_limit=3,        # keep last 3 checkpoints to save disk
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",          # set to "wandb" if you want tracking
        dataloader_num_workers=2,
        group_by_length=True,       # reduces padding, speeds up training
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LEN,
        packing=False,
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    if resume_from:
        logger.info("Resuming from checkpoint: %s", resume_from)
        trainer.train(resume_from_checkpoint=resume_from)
    else:
        trainer.train()

    logger.info("Training complete.")

    # ── Merge LoRA weights into base model and save ───────────────────────────
    logger.info("Merging LoRA weights into base model…")
    from peft import PeftModel

    # Reload base model in fp16 for merging (can't merge in 4-bit)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="cpu",
        token=hf_token or os.getenv("HF_TOKEN"),
        trust_remote_code=True,
    )
    peft_model = PeftModel.from_pretrained(base, checkpoint_dir)
    merged = peft_model.merge_and_unload()

    logger.info("Saving merged model to %s …", output_dir)
    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Done. Merged model saved to %s", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for ICD-10 coding")
    parser.add_argument("--train-file", default="dataset/train.jsonl")
    parser.add_argument("--eval-file", default="dataset/eval.jsonl")
    parser.add_argument("--output-dir", default="finetuned-model")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--resume-from", default=None, help="Resume from checkpoint path")
    parser.add_argument("--hf-token", default=None)
    args = parser.parse_args()

    main(
        train_file=args.train_file,
        eval_file=args.eval_file,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        hf_token=args.hf_token,
    )
