"""
Download MedSynth from HuggingFace and format into instruction-following JSONL pairs.

Output:
  dataset/train.jsonl  — 8,000 training examples
  dataset/eval.jsonl   — 1,000 evaluation examples

Usage:
  python scripts/prepare_dataset.py [--hf-token HF_TOKEN]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

DATASET_NAME = "Ahmad0067/MedSynth"
TRAIN_SIZE = 8_000
EVAL_SIZE = 1_000
SEED = 42


def format_example(note: str, icd10_code: str) -> dict:
    return {
        "instruction": "Given the following clinical note, identify the correct ICD-10 code.",
        "input": note.strip(),
        "output": icd10_code.strip(),
    }


def write_jsonl(records: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logger.info("Wrote %d examples → %s", len(records), path)


def main(hf_token: str | None = None) -> None:
    from datasets import load_dataset

    logger.info("Loading %s from HuggingFace…", DATASET_NAME)
    kwargs = {}
    if hf_token or os.getenv("HF_TOKEN"):
        kwargs["token"] = hf_token or os.getenv("HF_TOKEN")
    ds = load_dataset(DATASET_NAME, **kwargs)

    # Combine all splits then reshuffle
    all_data = []
    for split_name, split in ds.items():
        for row in split:
            # Column name has a leading space in this dataset: ' Note'
            note = (
                row.get(" Note") or row.get("Note") or row.get("note")
                or row.get("Dialogue") or ""
            ).strip()
            code = (
                row.get("ICD10") or row.get("icd10") or row.get("label") or ""
            ).strip()
            if note and code:
                all_data.append((note, code))

    logger.info("Total usable examples: %d", len(all_data))

    if len(all_data) < TRAIN_SIZE + EVAL_SIZE:
        logger.warning(
            "Dataset has only %d examples; requested %d + %d.",
            len(all_data),
            TRAIN_SIZE,
            EVAL_SIZE,
        )

    random.seed(SEED)
    random.shuffle(all_data)

    train_raw = all_data[:TRAIN_SIZE]
    eval_raw = all_data[TRAIN_SIZE : TRAIN_SIZE + EVAL_SIZE]

    train_records = [format_example(n, c) for n, c in train_raw]
    eval_records = [format_example(n, c) for n, c in eval_raw]

    write_jsonl(train_records, "dataset/train.jsonl")
    write_jsonl(eval_records, "dataset/eval.jsonl")

    logger.info("Dataset preparation complete.")
    logger.info("  Train: %d  |  Eval: %d", len(train_records), len(eval_records))

    # Print a sample
    sample = train_records[0]
    logger.info("\nSample record:\n%s", json.dumps(sample, indent=2)[:600])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare MedSynth dataset")
    parser.add_argument("--hf-token", default=None, help="HuggingFace access token")
    args = parser.parse_args()
    main(hf_token=args.hf_token)
