"""
Build the Milvus vector store with ICD-10 code descriptions.

Steps:
  1. Load ICD-10 descriptions from HuggingFace (awacke1/ICD10-Clinical-Terminology)
  2. Fit BM25 on the corpus; save model to ./bm25_model/
  3. Embed descriptions with MedCPT Article Encoder (dense 768-d)
  4. Generate sparse BM25 vectors
  5. Insert all records into Milvus (collection: icd10_codes)
  6. Create IVF_FLAT (dense) and SPARSE_INVERTED_INDEX (sparse) indexes

Usage:
  python scripts/build_vector_store.py
  python scripts/build_vector_store.py --recreate --hf-token TOKEN --batch-size 128
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import Iterator

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.config import (
    BM25_MODEL_PATH,
    COLLECTION_NAME,
    EMBEDDING_DIM,
    ICD10_DATASET,
    MEDCPT_ARTICLE_ENCODER,
    MILVUS_NLIST,
    MILVUS_TOKEN,
    MILVUS_URI,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_icd10_descriptions(hf_token: str | None = None) -> list[tuple[str, str]]:
    from datasets import load_dataset

    logger.info("Loading ICD-10 dataset: %s", ICD10_DATASET)
    kwargs = {}
    if hf_token or os.getenv("HF_TOKEN"):
        kwargs["token"] = hf_token or os.getenv("HF_TOKEN")
    ds = load_dataset(ICD10_DATASET, **kwargs)

    records: list[tuple[str, str]] = []
    seen: set[str] = set()

    for split in ds.values():
        for row in split:
            code = (
                row.get("Code") or row.get("code") or row.get("ICD10") or ""
            ).strip()
            desc = (
                row.get("Description") or row.get("description")
                or row.get("long_description") or ""
            ).strip()
            if code and desc and code not in seen:
                records.append((code, desc[:999]))  # VARCHAR(1000) limit
                seen.add(code)

    logger.info("Loaded %d unique ICD-10 codes.", len(records))
    return records


def batched(items: list, size: int) -> Iterator[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def encode_batch(texts: list[str], tokenizer, model, device: str) -> np.ndarray:
    enc = tokenizer(
        texts, truncation=True, padding=True, max_length=512, return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        out = model(**enc)
    vecs = out.last_hidden_state[:, 0, :].cpu().numpy()
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return (vecs / np.maximum(norms, 1e-9)).astype(np.float32)


def create_collection(recreate: bool = False):
    from pymilvus import (
        Collection,
        CollectionSchema,
        DataType,
        FieldSchema,
        connections,
        utility,
    )

    connections.connect(alias="default", uri=MILVUS_URI, token=MILVUS_TOKEN)
    logger.info("Connected to Milvus.")

    if utility.has_collection(COLLECTION_NAME):
        if recreate:
            utility.drop_collection(COLLECTION_NAME)
            logger.info("Dropped existing collection '%s'.", COLLECTION_NAME)
        else:
            logger.info(
                "Collection '%s' already exists. Use --recreate to rebuild.",
                COLLECTION_NAME,
            )
            col = Collection(COLLECTION_NAME)
            if col.num_entities > 0:
                logger.info("Collection has %d entities — nothing to do.", col.num_entities)
                return None
            return col

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="code", dtype=DataType.VARCHAR, max_length=20),
        FieldSchema(name="description", dtype=DataType.VARCHAR, max_length=1000),
        FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
        FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
    ]
    schema = CollectionSchema(
        fields=fields,
        description="ICD-10 code descriptions — dense + BM25 sparse vectors",
        enable_dynamic_field=False,
    )
    col = Collection(name=COLLECTION_NAME, schema=schema, consistency_level="Strong")
    logger.info("Created collection '%s'.", COLLECTION_NAME)
    return col


def create_indexes(collection) -> None:
    logger.info("Creating dense vector index (IVF_FLAT, COSINE)…")
    collection.create_index(
        field_name="dense_vector",
        index_params={
            "metric_type": "COSINE",
            "index_type": "IVF_FLAT",
            "params": {"nlist": MILVUS_NLIST},
        },
        index_name="dense_idx",
    )

    logger.info("Creating sparse vector index (SPARSE_INVERTED_INDEX, IP)…")
    collection.create_index(
        field_name="sparse_vector",
        index_params={
            "metric_type": "IP",
            "index_type": "SPARSE_INVERTED_INDEX",
            "params": {"drop_ratio_build": 0.2},
        },
        index_name="sparse_idx",
    )
    logger.info("Indexes created.")


def main(batch_size: int, device: str | None, recreate: bool, hf_token: str | None) -> None:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)

    records = load_icd10_descriptions(hf_token=hf_token)
    codes = [r[0] for r in records]
    descriptions = [r[1] for r in records]

    collection = create_collection(recreate=recreate)
    if collection is None:
        return  # already populated and --recreate not set

    # Fit BM25 and save
    logger.info("Fitting BM25 on %d descriptions…", len(descriptions))
    from pymilvus.model.sparse import BM25EmbeddingFunction
    bm25 = BM25EmbeddingFunction()
    bm25.fit(descriptions)
    os.makedirs(BM25_MODEL_PATH, exist_ok=True)
    bm25_file = os.path.join(BM25_MODEL_PATH, "bm25_params.json")
    bm25.save(bm25_file)
    logger.info("BM25 model saved to %s.", bm25_file)

    # Load MedCPT Article Encoder
    from transformers import AutoModel, AutoTokenizer
    logger.info("Loading %s…", MEDCPT_ARTICLE_ENCODER)
    tokenizer = AutoTokenizer.from_pretrained(MEDCPT_ARTICLE_ENCODER)
    model = AutoModel.from_pretrained(MEDCPT_ARTICLE_ENCODER).to(device)
    model.eval()

    # Embed and insert in batches
    logger.info("Embedding and inserting %d records (batch=%d)…", len(records), batch_size)
    desc_batches = list(batched(descriptions, batch_size))
    code_batches = list(batched(codes, batch_size))
    total_inserted = 0

    for i, (desc_batch, code_batch) in enumerate(
        tqdm(zip(desc_batches, code_batches), total=len(desc_batches), desc="Inserting")
    ):
        dense_vecs = encode_batch(desc_batch, tokenizer, model, device)
        sparse_vecs = bm25.encode_documents(desc_batch)

        collection.insert([code_batch, desc_batch, dense_vecs.tolist(), sparse_vecs])
        total_inserted += len(code_batch)

        if (i + 1) % 10 == 0:
            collection.flush()

    collection.flush()
    logger.info("Inserted %d records.", total_inserted)

    create_indexes(collection)

    collection.load()
    logger.info(
        "Vector store ready. '%s' has %d entities.",
        COLLECTION_NAME,
        collection.num_entities,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build ICD-10 Milvus vector store")
    parser.add_argument("--batch-size", type=int, default=128, help="Encoding + insert batch size")
    parser.add_argument("--device", default=None, help="cpu | cuda")
    parser.add_argument("--recreate", action="store_true", help="Drop and rebuild collection")
    parser.add_argument("--hf-token", default=None, help="HuggingFace API token")
    args = parser.parse_args()
    main(
        batch_size=args.batch_size,
        device=args.device,
        recreate=args.recreate,
        hf_token=args.hf_token,
    )
