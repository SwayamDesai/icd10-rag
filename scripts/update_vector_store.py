"""
Incremental vector store updater — run via cron (e.g. weekly).

Compares the live ICD-10 dataset against codes already in Milvus and:
  - Inserts new codes
  - Re-embeds codes whose description has changed
  - (Does not delete removed codes — requires manual review)

Designed to run unattended; logs a summary on completion.

Usage:
  python scripts/update_vector_store.py
Cron:
  0 2 * * 0  cd /app && python scripts/update_vector_store.py >> /var/log/icd10_update.log 2>&1
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone

import numpy as np
import torch
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

from src.config import (
    BM25_MODEL_PATH,
    COLLECTION_NAME,
    EMBEDDING_DIM,
    ICD10_DATASET,
    MEDCPT_QUERY_ENCODER,
    MILVUS_TOKEN,
    MILVUS_URI,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def fetch_live_codes() -> dict[str, str]:
    """Return {code: description} from HuggingFace."""
    from datasets import load_dataset

    ds = load_dataset(ICD10_DATASET, trust_remote_code=True)
    out: dict[str, str] = {}
    for split in ds.values():
        for row in split:
            code = (
                row.get("code") or row.get("Code") or row.get("ICD10") or ""
            ).strip()
            desc = (
                row.get("description")
                or row.get("Description")
                or row.get("long_description")
                or ""
            ).strip()
            if code and desc:
                out[code] = desc
    return out


def fetch_stored_codes(collection) -> dict[str, str]:
    """Query Milvus to get all (code, description) stored."""
    collection.load()
    results = collection.query(
        expr="id >= 0",
        output_fields=["code", "description"],
        limit=100_000,
    )
    return {r["code"]: r["description"] for r in results}


def encode_descriptions(
    texts: list[str], tokenizer, model, device: str
) -> np.ndarray:
    all_embs: list[np.ndarray] = []
    bs = 128
    for i in range(0, len(texts), bs):
        batch = texts[i : i + bs]
        enc = tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = model(**enc)
        embs = out.last_hidden_state[:, 0, :].cpu().numpy()
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        all_embs.append((embs / np.maximum(norms, 1e-9)).astype(np.float32))
    return np.vstack(all_embs) if all_embs else np.empty((0, EMBEDDING_DIM), dtype=np.float32)


def main() -> None:
    from pymilvus import Collection, connections

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Update started at %s (device: %s)", datetime.now(timezone.utc).isoformat(), device)

    # Connect
    connections.connect(alias="default", uri=MILVUS_URI, token=MILVUS_TOKEN)
    collection = Collection(COLLECTION_NAME)

    # Diff
    logger.info("Fetching live ICD-10 codes from HuggingFace…")
    live = fetch_live_codes()
    logger.info("Fetching stored codes from Milvus…")
    stored = fetch_stored_codes(collection)

    new_codes = {c: d for c, d in live.items() if c not in stored}
    changed_codes = {
        c: d for c, d in live.items() if c in stored and stored[c] != d
    }

    logger.info(
        "Diff — new: %d  |  changed: %d  |  unchanged: %d",
        len(new_codes),
        len(changed_codes),
        len(stored) - len(changed_codes),
    )

    if not new_codes and not changed_codes:
        logger.info("Nothing to update. Exiting.")
        return

    # Load models
    from transformers import AutoModel, AutoTokenizer
    from pymilvus.model.sparse import BM25EmbeddingFunction

    logger.info("Loading encoder and BM25…")
    tokenizer = AutoTokenizer.from_pretrained(MEDCPT_QUERY_ENCODER)
    model = AutoModel.from_pretrained(MEDCPT_QUERY_ENCODER).to(device)
    model.eval()

    bm25 = BM25EmbeddingFunction()
    bm25_path = os.path.join(BM25_MODEL_PATH, "bm25_params.json")
    if os.path.exists(bm25_path):
        bm25.load(BM25_MODEL_PATH)
    else:
        logger.warning("BM25 model not found — fitting on all live descriptions.")
        bm25.fit(list(live.values()))
        bm25.save(BM25_MODEL_PATH)

    # Handle changed codes: delete old entries, then re-insert
    if changed_codes:
        logger.info("Deleting %d changed code entries…", len(changed_codes))
        code_list = list(changed_codes.keys())
        # Milvus delete by expression
        expr = "code in [" + ", ".join(f'"{c}"' for c in code_list) + "]"
        collection.delete(expr)
        collection.flush()

    # Insert new + re-insert changed
    to_insert = {**new_codes, **changed_codes}
    codes_list = list(to_insert.keys())
    descs_list = list(to_insert.values())

    logger.info("Encoding %d descriptions…", len(descs_list))
    dense_vecs = encode_descriptions(descs_list, tokenizer, model, device)
    sparse_vecs = bm25.encode_documents(descs_list)

    logger.info("Inserting %d records…", len(codes_list))
    collection.insert([codes_list, descs_list, dense_vecs.tolist(), sparse_vecs])
    collection.flush()

    logger.info(
        "Update complete. Inserted/updated %d records. Total entities: %d",
        len(to_insert),
        collection.num_entities,
    )


if __name__ == "__main__":
    main()
