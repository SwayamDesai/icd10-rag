"""
Hybrid retrieval pipeline:
  1. Encode clinical note with MedCPT Query Encoder (dense 768-d)
  2. Encode with BM25 (sparse)
  3. Hybrid search in Milvus (WeightedRanker, alpha=0.5)
  4. Rerank top-50 with MedCPT Cross-Encoder
  5. Return top-5 candidates

All heavy models are loaded once at construction time and reused across requests.
"""
from __future__ import annotations

import logging
import os
import re
from typing import NamedTuple

import numpy as np
import torch

from src.config import (
    BM25_MODEL_PATH,
    COLLECTION_NAME,
    EMBEDDING_DIM,
    HYBRID_ALPHA,
    MEDCPT_CROSS_ENCODER,
    MEDCPT_QUERY_ENCODER,
    MILVUS_NPROBE,
    MILVUS_TOKEN,
    MILVUS_URI,
    TOP_K_RERANK,
    TOP_K_RETRIEVE,
)

logger = logging.getLogger(__name__)


# ── Diagnosis extraction ──────────────────────────────────────────────────────
# Long SOAP-format clinical notes hurt retrieval — ICD-10 descriptions are short
# noun phrases. Extracting just the Diagnosis/Assessment block before encoding
# lifted recall@5 from 50% to 64% on our eval set.

_END_SECTION = re.compile(
    r"(?i)\n\s*\*{0,2}\s*(?:\d+\s*\.\s*)?(?:plan|treatment|medication|recommendation|"
    r"follow.?up|education|referral|next appointment|imaging|lab work|lifestyle|"
    r"environmental|review|prognosis)\b\s*:?\*{0,2}"
)


def extract_diagnosis(note: str) -> str:
    """Pull the Diagnosis (preferred) or Assessment block from a SOAP note.

    Falls back to the first 512 chars of the note if neither marker is found.
    """
    for label in ("diagnoses", "diagnosis", "assessment"):
        match = re.search(
            rf"(?i)\*{{0,2}}\s*(?:\d+\s*\.\s*)?{label}\s*:?\*{{0,2}}\s*\n",
            note,
        )
        if not match:
            continue
        start = match.end()
        end_match = _END_SECTION.search(note, pos=start)
        end = end_match.start() if end_match else min(start + 800, len(note))
        text = note[start:end]

        text = re.sub(r"\*+", "", text)
        text = re.sub(r"^[\s\-•\d\.]+", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s+", " ", text).strip()

        if text and len(text) > 10:
            return text[:512]

    return note[:512]


class Candidate(NamedTuple):
    code: str
    description: str
    score: float


class Retriever:
    """
    Thread-safe retriever.  Instantiate once at app startup.
    """

    def __init__(self) -> None:
        self._connect_milvus()
        self._load_dense_encoder()
        self._load_bm25()
        self._load_cross_encoder()

    # ── initialisation ────────────────────────────────────────────────────────

    def _connect_milvus(self) -> None:
        from pymilvus import Collection, connections

        connections.connect(alias="default", uri=MILVUS_URI, token=MILVUS_TOKEN)
        self._collection = Collection(COLLECTION_NAME)
        self._collection.load()
        logger.info("Connected to Milvus collection '%s'.", COLLECTION_NAME)

    def _load_dense_encoder(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        logger.info("Loading MedCPT Query Encoder…")
        self._query_tokenizer = AutoTokenizer.from_pretrained(MEDCPT_QUERY_ENCODER)
        self._query_model = AutoModel.from_pretrained(MEDCPT_QUERY_ENCODER)
        self._query_model.eval()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._query_model.to(self._device)
        logger.info("MedCPT Query Encoder loaded on %s.", self._device)

    def _load_bm25(self) -> None:
        from pymilvus.model.sparse import BM25EmbeddingFunction

        bm25_path = os.path.join(BM25_MODEL_PATH, "bm25_params.json")
        if os.path.exists(bm25_path):
            self._bm25 = BM25EmbeddingFunction()
            self._bm25.load(bm25_path)
            logger.info("BM25 model loaded from %s.", bm25_path)
        else:
            logger.warning(
                "BM25 model not found at %s. Run scripts/build_vector_store.py first. "
                "Retrieval will use dense-only search as fallback.",
                BM25_MODEL_PATH,
            )
            self._bm25 = None

    def _load_cross_encoder(self) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger.info("Loading MedCPT Cross-Encoder…")
        self._ce_tokenizer = AutoTokenizer.from_pretrained(MEDCPT_CROSS_ENCODER)
        self._ce_model = AutoModelForSequenceClassification.from_pretrained(
            MEDCPT_CROSS_ENCODER
        )
        self._ce_model.eval()
        self._ce_model.to(self._device)
        logger.info("MedCPT Cross-Encoder loaded.")

    # ── public API ────────────────────────────────────────────────────────────

    def encode(self, text: str) -> np.ndarray:
        """Return MedCPT CLS embedding (768-d float32 numpy array)."""
        encoded = self._query_tokenizer(
            [text],
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        ).to(self._device)
        with torch.no_grad():
            output = self._query_model(**encoded)
        embedding = output.last_hidden_state[:, 0, :].cpu().numpy()[0]
        norm = np.linalg.norm(embedding)
        return (embedding / norm).astype(np.float32)

    def retrieve(self, note: str, query_embedding: np.ndarray) -> list[Candidate]:
        """
        Hybrid Milvus search returning up to TOP_K_RETRIEVE candidates
        before cross-encoder reranking.
        """
        from pymilvus import AnnSearchRequest, WeightedRanker

        dense_req = AnnSearchRequest(
            data=[query_embedding.tolist()],
            anns_field="dense_vector",
            param={"metric_type": "COSINE", "params": {"nprobe": MILVUS_NPROBE}},
            limit=TOP_K_RETRIEVE,
        )

        requests = [dense_req]
        weights = [1.0]

        if self._bm25 is not None:
            try:
                sparse_vec = self._bm25.encode_queries([note])
                sparse_req = AnnSearchRequest(
                    data=sparse_vec,
                    anns_field="sparse_vector",
                    param={
                        "metric_type": "IP",
                        "params": {"drop_ratio_search": 0.2},
                    },
                    limit=TOP_K_RETRIEVE,
                )
                requests = [sparse_req, dense_req]
                weights = [1.0 - HYBRID_ALPHA, HYBRID_ALPHA]
            except Exception as exc:
                logger.warning("BM25 encoding failed, using dense-only: %s", exc)

        hits = self._collection.hybrid_search(
            reqs=requests,
            rerank=WeightedRanker(*weights),
            limit=TOP_K_RETRIEVE,
            output_fields=["code", "description"],
        )

        candidates: list[Candidate] = []
        for hit in hits[0]:
            candidates.append(
                Candidate(
                    code=hit.entity.get("code"),
                    description=hit.entity.get("description"),
                    score=float(hit.score),
                )
            )
        return candidates

    def rerank(self, note: str, candidates: list[Candidate]) -> list[Candidate]:
        """Cross-encoder reranking; returns up to TOP_K_RERANK candidates sorted by score."""
        if not candidates:
            return []

        pairs = [
            [note, f"{c.code}: {c.description}"]
            for c in candidates
        ]
        encoded = self._ce_tokenizer(
            pairs,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            logits = self._ce_model(**encoded).logits.squeeze(-1)

        scores = logits.cpu().tolist()
        if isinstance(scores, float):
            scores = [scores]

        scored = sorted(
            zip(candidates, scores), key=lambda x: x[1], reverse=True
        )
        return [
            Candidate(code=c.code, description=c.description, score=float(s))
            for c, s in scored[:TOP_K_RERANK]
        ]

    def search(self, note: str, query_embedding: np.ndarray) -> list[Candidate]:
        """Full retrieve → rerank pipeline. Entry point for the API."""
        candidates = self.retrieve(note, query_embedding)
        return self.rerank(note, candidates)
