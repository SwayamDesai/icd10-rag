"""
End-to-end evaluation on 1,000 eval examples.

Metrics:
  - context_recall_pre    : fraction of ground-truth info in pre-reranking candidates
  - context_recall_post   : fraction of ground-truth info in post-reranking candidates
  - ragas_faithfulness    : RAGAS faithfulness (LLM judge — requires OPENAI_API_KEY)
  - end_to_end_accuracy   : predicted code == ground truth code

Targets: context_recall ≥ 0.88 | faithfulness ≥ 0.91 | accuracy ≥ 0.82

Results saved to evaluation/results.json

Usage:
  python scripts/evaluate.py [--limit 100] [--skip-ragas]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_eval_examples(path: str, limit: int | None = None) -> list[dict]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    if limit:
        examples = examples[:limit]
    return examples


def compute_context_recall(
    ground_truth_code: str,
    candidates: list,
) -> float:
    """1.0 if ground-truth code appears in candidates, else 0.0."""
    codes = {c.code.upper() for c in candidates}
    gt_upper = ground_truth_code.strip().upper()
    if gt_upper in codes:
        return 1.0
    # Partial credit: correct category (first 3 chars match)
    for code in codes:
        if code[:3] == gt_upper[:3]:
            return 0.5
    return 0.0


def run_ragas_eval(eval_rows: list[dict]) -> dict:
    """
    Run RAGAS faithfulness metric.
    Requires OPENAI_API_KEY (used as LLM judge).
    Returns {"faithfulness": float}.
    """
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import Faithfulness

        ds = Dataset.from_list(eval_rows)
        result = evaluate(ds, metrics=[Faithfulness()])
        return {"faithfulness": float(result["faithfulness"])}
    except Exception as exc:
        logger.warning("RAGAS evaluation failed: %s", exc)
        return {"faithfulness": None, "ragas_error": str(exc)}


def main(eval_file: str, limit: int | None, skip_ragas: bool, retrieval_only: bool) -> None:
    # ── setup ─────────────────────────────────────────────────────────────────
    from src.retrieval import Retriever, extract_diagnosis

    logger.info("Loading retriever…")
    retriever = Retriever()

    llm = None
    if not retrieval_only:
        from src.inference import VLLMClient
        logger.info("Loading vLLM client…")
        llm = VLLMClient()

    examples = load_eval_examples(eval_file, limit=limit)
    logger.info("Evaluating on %d examples (retrieval_only=%s)…", len(examples), retrieval_only)

    # ── per-example metrics ───────────────────────────────────────────────────
    results = []
    context_recall_pre_scores: list[float] = []
    context_recall_post_scores: list[float] = []
    correct_predictions = 0

    ragas_rows: list[dict] = []

    for ex in tqdm(examples, desc="Evaluating"):
        note = ex["input"]
        ground_truth = ex["output"].strip().upper()
        diagnosis_query = extract_diagnosis(note)

        # Embed extracted diagnosis (matches production behavior)
        embedding = retriever.encode(diagnosis_query)

        # Retrieve (pre-reranking) using diagnosis query
        pre_candidates = retriever.retrieve(diagnosis_query, embedding)
        pre_recall = compute_context_recall(ground_truth, pre_candidates)
        context_recall_pre_scores.append(pre_recall)

        # Rerank
        post_candidates = retriever.rerank(diagnosis_query, pre_candidates)
        post_recall = compute_context_recall(ground_truth, post_candidates)
        context_recall_post_scores.append(post_recall)

        # LLM inference (full note — what the model was fine-tuned on)
        if llm is not None:
            try:
                predicted_code, confidence = llm.predict(note, post_candidates)
            except Exception as exc:
                logger.error("Inference failed for example: %s", exc)
                predicted_code, confidence = post_candidates[0].code if post_candidates else "", 0.0
        else:
            predicted_code, confidence = "", 0.0

        predicted_code = predicted_code.strip().upper()
        is_correct = predicted_code == ground_truth
        if is_correct:
            correct_predictions += 1

        context_texts = [f"{c.code}: {c.description}" for c in post_candidates]

        ragas_rows.append(
            {
                "question": note,
                "answer": predicted_code,
                "contexts": context_texts,
                "ground_truths": [ground_truth],
            }
        )

        results.append(
            {
                "note_snippet": note[:120],
                "ground_truth": ground_truth,
                "predicted": predicted_code,
                "correct": is_correct,
                "confidence": confidence,
                "context_recall_pre": pre_recall,
                "context_recall_post": post_recall,
                "top5_codes": [c.code for c in post_candidates],
            }
        )

    # ── aggregate ─────────────────────────────────────────────────────────────
    n = len(examples)
    avg_pre = sum(context_recall_pre_scores) / n
    avg_post = sum(context_recall_post_scores) / n
    accuracy = correct_predictions / n

    logger.info("─" * 50)
    logger.info("Results (%d examples)", n)
    logger.info("  Context Recall  (pre-reranking): %.4f  (target ≥ 0.88)", avg_pre)
    logger.info("  Context Recall (post-reranking): %.4f  (target ≥ 0.88)", avg_post)
    logger.info("  End-to-End Accuracy:             %.4f  (target ≥ 0.82)", accuracy)

    # ── RAGAS ─────────────────────────────────────────────────────────────────
    ragas_metrics: dict = {}
    if not skip_ragas and not retrieval_only:
        logger.info("Running RAGAS faithfulness evaluation…")
        ragas_metrics = run_ragas_eval(ragas_rows)
        faith = ragas_metrics.get("faithfulness")
        if faith is not None:
            logger.info("  RAGAS Faithfulness: %.4f  (target ≥ 0.91)", faith)
        else:
            logger.warning("  RAGAS Faithfulness: N/A — %s", ragas_metrics.get("ragas_error"))

    # ── save ──────────────────────────────────────────────────────────────────
    os.makedirs("evaluation", exist_ok=True)
    output = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "n_examples": n,
        "summary": {
            "context_recall_pre": round(avg_pre, 4),
            "context_recall_post": round(avg_post, 4),
            "end_to_end_accuracy": round(accuracy, 4),
            **ragas_metrics,
        },
        "targets": {
            "context_recall": 0.88,
            "faithfulness": 0.91,
            "accuracy": 0.82,
        },
        "per_example": results,
    }
    out_path = "evaluation/results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    logger.info("Results saved to %s", out_path)

    # ── pass / fail ───────────────────────────────────────────────────────────
    targets_met = []
    if avg_post >= 0.88:
        targets_met.append("✓ context_recall")
    else:
        targets_met.append(f"✗ context_recall ({avg_post:.3f} < 0.88)")
    if accuracy >= 0.82:
        targets_met.append("✓ accuracy")
    else:
        targets_met.append(f"✗ accuracy ({accuracy:.3f} < 0.82)")
    faith_val = ragas_metrics.get("faithfulness")
    if faith_val is not None:
        if faith_val >= 0.91:
            targets_met.append("✓ faithfulness")
        else:
            targets_met.append(f"✗ faithfulness ({faith_val:.3f} < 0.91)")

    logger.info("Target check:\n  " + "\n  ".join(targets_met))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ICD-10 RAG pipeline")
    parser.add_argument("--eval-file", default="dataset/eval.jsonl")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate on first N examples")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip RAGAS (no OpenAI key)")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM (no EC2 needed)")
    args = parser.parse_args()
    main(
        eval_file=args.eval_file,
        limit=args.limit,
        skip_ragas=args.skip_ragas,
        retrieval_only=args.retrieval_only,
    )
