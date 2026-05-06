"""
Local sanity test of the retrieval pipeline (no LLM, no EC2 needed).

For each sample clinical note from dataset/eval.jsonl:
  1. Extract the Diagnosis/Assessment section (short, focused query)
  2. Encode with MedCPT Query Encoder
  3. Hybrid search Milvus (dense + BM25)
  4. Rerank top-50 with MedCPT Cross-Encoder → top-5
  5. Report whether the true ICD-10 code is in the top-5 (recall@5)
     and at rank 1 (recall@1)

Usage:
  python scripts/test_retrieval.py
  python scripts/test_retrieval.py --num-samples 50 --verbose
  python scripts/test_retrieval.py --full-note    # encode entire note (baseline)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

import src.retrieval as ret_mod
from src.retrieval import Retriever, extract_diagnosis

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_samples(path: str, n: int) -> list[dict]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            samples.append(json.loads(line))
            if len(samples) >= n:
                break
    return samples


def normalize_code(code: str) -> str:
    return code.replace(".", "").upper().strip()


def main(num_samples: int, verbose: bool, eval_path: str, full_note: bool, top_k: int, alpha: float) -> None:
    if top_k:
        ret_mod.TOP_K_RETRIEVE = top_k
    if alpha >= 0:
        ret_mod.HYBRID_ALPHA = alpha
    samples = load_samples(eval_path, num_samples)
    logger.info("Loaded %d eval samples from %s", len(samples), eval_path)
    logger.info(
        "Query mode: %s | TOP_K_RETRIEVE=%d | HYBRID_ALPHA=%.2f (dense=%.2f, BM25=%.2f)",
        "full note" if full_note else "extracted diagnosis",
        ret_mod.TOP_K_RETRIEVE,
        ret_mod.HYBRID_ALPHA,
        ret_mod.HYBRID_ALPHA,
        1.0 - ret_mod.HYBRID_ALPHA,
    )

    logger.info("Initializing Retriever (MedCPT + BM25 + Cross-Encoder + Milvus)…")
    retriever = Retriever()
    logger.info("Retriever ready.\n")

    hits_at_1 = 0
    hits_at_5 = 0

    for i, sample in enumerate(samples, 1):
        note = sample["input"]
        true_code = normalize_code(sample["output"])

        query = note if full_note else extract_diagnosis(note)
        query_emb = retriever.encode(query)
        candidates = retriever.search(query, query_emb)

        cand_codes = [normalize_code(c.code) for c in candidates]
        in_top1 = cand_codes[:1] == [true_code] if cand_codes else False
        in_top5 = true_code in cand_codes
        hits_at_1 += int(in_top1)
        hits_at_5 += int(in_top5)

        marker = "✓ top-1" if in_top1 else ("✓ top-5" if in_top5 else "✗ miss")
        print(f"[{i:3d}] truth={sample['output']:<10} {marker}")
        if verbose or not in_top5:
            if not full_note:
                print(f"       query: {query[:120]}{'…' if len(query) > 120 else ''}")
            for rank, c in enumerate(candidates, 1):
                tag = " ← truth" if normalize_code(c.code) == true_code else ""
                print(f"       {rank}. {c.code:<10} (score={c.score:.3f}) {c.description[:80]}{tag}")
            print()

    n = len(samples)
    print("=" * 60)
    print(f"Recall@1: {hits_at_1}/{n} = {hits_at_1/n:.1%}")
    print(f"Recall@5: {hits_at_5}/{n} = {hits_at_5/n:.1%}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local retrieval sanity test")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--eval-path", default="dataset/eval.jsonl")
    parser.add_argument("--full-note", action="store_true", help="Use full note as query (baseline)")
    parser.add_argument("--top-k", type=int, default=0, help="Override TOP_K_RETRIEVE (0 = use config)")
    parser.add_argument("--alpha", type=float, default=-1, help="Override HYBRID_ALPHA (dense weight, -1 = use config)")
    args = parser.parse_args()
    main(args.num_samples, args.verbose, args.eval_path, args.full_note, args.top_k, args.alpha)
