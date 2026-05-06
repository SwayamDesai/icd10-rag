"""
Redis Stack semantic cache.

On each query we:
  1. Embed the clinical note with MedCPT (768-d float32)
  2. Search the HNSW index for the nearest cached embedding
  3. Return the cached ICD-10 code if cosine similarity ≥ 0.92
  4. Otherwise return None → full RAG pipeline runs → result stored here

Gracefully degrades to no-op cache when Redis is unavailable so the
API never breaks due to a cache outage.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Optional

import numpy as np

from src.config import (
    CACHE_INDEX_NAME,
    CACHE_SIMILARITY_THRESHOLD,
    CACHE_TTL_SECONDS,
    EMBEDDING_DIM,
    REDIS_HOST,
    REDIS_PASSWORD,
    REDIS_PORT,
    REDIS_TLS,
)

logger = logging.getLogger(__name__)


class SemanticCache:
    """
    Redis Stack HNSW-backed semantic cache.
    Thread-safe; safe to instantiate once at app startup and share across requests.
    """

    def __init__(self) -> None:
        self._client = None
        self._available = False
        self._connect()

    # ── connection ────────────────────────────────────────────────────────────

    def _connect(self) -> None:
        try:
            import redis
            from redis.commands.search.field import NumericField, TextField, VectorField
            from redis.commands.search.index_definition import IndexDefinition, IndexType

            kwargs: dict = {
                "host": REDIS_HOST,
                "port": REDIS_PORT,
                "decode_responses": False,
                "socket_connect_timeout": 5,
                "socket_timeout": 5,
                "retry_on_timeout": True,
            }
            if REDIS_PASSWORD:
                kwargs["password"] = REDIS_PASSWORD
            if REDIS_TLS:
                kwargs["ssl"] = True
                kwargs["ssl_cert_reqs"] = "none"

            self._client = redis.Redis(**kwargs)
            self._client.ping()
            self._ensure_index()
            self._available = True
            logger.info("Redis semantic cache connected at %s:%d", REDIS_HOST, REDIS_PORT)
        except Exception as exc:
            logger.warning(
                "Redis cache unavailable — falling back to no-op cache. Reason: %s", exc
            )
            self._available = False

    def _ensure_index(self) -> None:
        """Create the HNSW vector index if it does not already exist."""
        from redis.commands.search.field import NumericField, TextField, VectorField
        from redis.commands.search.index_definition import IndexDefinition, IndexType

        try:
            self._client.ft(CACHE_INDEX_NAME).info()
            logger.debug("Cache index '%s' already exists.", CACHE_INDEX_NAME)
        except Exception:
            schema = (
                VectorField(
                    "embedding",
                    "HNSW",
                    {
                        "TYPE": "FLOAT32",
                        "DIM": EMBEDDING_DIM,
                        "DISTANCE_METRIC": "COSINE",
                        "M": 16,
                        "EF_CONSTRUCTION": 200,
                    },
                ),
                TextField("icd10_code"),
                TextField("description"),
                NumericField("created_at"),
            )
            self._client.ft(CACHE_INDEX_NAME).create_index(
                schema,
                definition=IndexDefinition(
                    prefix=["cache:"],
                    index_type=IndexType.HASH,
                ),
            )
            logger.info("Created Redis HNSW index '%s'.", CACHE_INDEX_NAME)

    # ── public API ────────────────────────────────────────────────────────────

    def get(self, query_embedding: np.ndarray) -> Optional[dict]:
        """
        Return cached result dict {icd10_code, description} or None on miss / error.
        """
        if not self._available:
            return None
        try:
            from redis.commands.search.query import Query

            vec_bytes = query_embedding.astype(np.float32).tobytes()
            q = (
                Query("*=>[KNN 1 @embedding $vec AS __score]")
                .return_fields("icd10_code", "description", "__score")
                .dialect(2)
            )
            results = self._client.ft(CACHE_INDEX_NAME).search(
                q, query_params={"vec": vec_bytes}
            )
            if results.total == 0:
                return None

            top = results.docs[0]
            # Redis COSINE distance ∈ [0, 2]; convert to similarity ∈ [-1, 1]
            distance = float(top.__score)
            similarity = 1.0 - distance
            if similarity >= CACHE_SIMILARITY_THRESHOLD:
                logger.debug("Cache HIT (similarity=%.4f)", similarity)
                return {"icd10_code": top.icd10_code, "description": top.description}

            logger.debug("Cache MISS (best similarity=%.4f)", similarity)
            return None
        except Exception as exc:
            logger.warning("Cache get error (treating as miss): %s", exc)
            return None

    def set(self, query_embedding: np.ndarray, icd10_code: str, description: str) -> None:
        """Store a new (embedding, result) pair. Silently ignores errors."""
        if not self._available:
            return
        try:
            digest = hashlib.md5(query_embedding.tobytes()).hexdigest()
            key = f"cache:{digest}"
            self._client.hset(
                key,
                mapping={
                    "embedding": query_embedding.astype(np.float32).tobytes(),
                    "icd10_code": icd10_code,
                    "description": description,
                    "created_at": int(time.time()),
                },
            )
            self._client.expire(key, CACHE_TTL_SECONDS)
            logger.debug("Cached result for key %s", key)
        except Exception as exc:
            logger.warning("Cache set error (ignoring): %s", exc)

    @property
    def available(self) -> bool:
        return self._available

    def flush(self) -> int:
        """Delete all cache entries. Returns number of keys deleted."""
        if not self._available:
            return 0
        keys = self._client.keys("cache:*")
        if keys:
            return self._client.delete(*keys)
        return 0
