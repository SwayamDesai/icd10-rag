"""
vLLM inference client (OpenAI-compatible API).

Connects to the vLLM server running on EC2 and submits chat completion
requests. Validates that the returned code is within the candidate list
and flags low-confidence predictions.
"""
from __future__ import annotations

import logging
import re
from typing import Optional

from src.config import (
    INFERENCE_PROMPT_TEMPLATE,
    VLLM_BASE_URL,
    VLLM_MAX_TOKENS,
    VLLM_MODEL_NAME,
    VLLM_TEMPERATURE,
    VLLM_TIMEOUT_SECONDS,
)
from src.retrieval import Candidate

logger = logging.getLogger(__name__)

# ICD-10 code format: letter + 2 digits, optionally followed by . and more chars
_ICD10_PATTERN = re.compile(r"^[A-Z]\d{2}(\.\d+)?$", re.IGNORECASE)


class VLLMClient:
    """
    Stateless vLLM client.  Instantiate once at startup; reuse across requests.
    Raises RuntimeError with a human-readable message if EC2 is unreachable.
    """

    def __init__(self) -> None:
        self._client = self._build_client()

    def _build_client(self):
        try:
            from openai import OpenAI

            return OpenAI(
                base_url=VLLM_BASE_URL,
                api_key="EMPTY",  # vLLM does not require a real key
                timeout=VLLM_TIMEOUT_SECONDS,
            )
        except ImportError as exc:
            raise ImportError("Install the 'openai' package: pip install openai") from exc

    # ── public API ────────────────────────────────────────────────────────────

    def predict(
        self,
        note: str,
        candidates: list[Candidate],
    ) -> tuple[str, float]:
        """
        Run LLM inference over the candidate list.

        Returns:
            (icd10_code, confidence) where confidence is in [0, 1].
            Confidence < 0.6 indicates the model returned something not in
            the top-5 candidates; the pipeline falls back to rank-1.
        """
        if not candidates:
            raise ValueError("No candidates provided to inference.")

        candidate_lines = "\n".join(
            f"{i + 1}. {c.code}: {c.description}" for i, c in enumerate(candidates)
        )
        valid_codes = {c.code.upper() for c in candidates}

        # Use the Alpaca prompt format the model was fine-tuned on.
        # Going through chat.completions would apply Llama-3 chat tokens the
        # model has never seen during fine-tuning, degrading accuracy.
        prompt = INFERENCE_PROMPT_TEMPLATE.format(
            note=note, candidates=candidate_lines
        )

        try:
            response = self._client.completions.create(
                model=VLLM_MODEL_NAME,
                prompt=prompt,
                max_tokens=VLLM_MAX_TOKENS,
                temperature=VLLM_TEMPERATURE,
                stop=["###", "\n\n"],
            )
        except Exception as exc:
            self._handle_connection_error(exc)
            raise  # unreachable — _handle_connection_error always raises

        raw = response.choices[0].text.strip().upper()
        logger.debug("vLLM raw output: '%s'", raw)

        # Clean up any surrounding punctuation or whitespace
        predicted = re.sub(r"[^A-Z0-9.]", "", raw)

        # Exact match in candidate list
        if predicted in valid_codes:
            return predicted, 0.95

        # Partial match: correct chapter/category prefix (e.g. E11 matches E11.21)
        for code in sorted(valid_codes):
            if predicted.startswith(code[:3]) or code.startswith(predicted[:3]):
                logger.warning(
                    "LLM returned '%s' which is not in candidates; "
                    "falling back to partial match '%s' (low confidence).",
                    predicted,
                    code,
                )
                return code, 0.45

        # No match at all — return top reranked candidate as fallback
        fallback = candidates[0].code
        logger.warning(
            "LLM returned '%s' not in candidates %s. "
            "Falling back to rank-1 candidate '%s' (very low confidence).",
            predicted,
            list(valid_codes),
            fallback,
        )
        return fallback, 0.30

    def health_check(self) -> bool:
        """Return True if the vLLM server is reachable."""
        try:
            self._client.models.list()
            return True
        except Exception:
            return False

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _handle_connection_error(exc: Exception) -> None:
        from openai import APIConnectionError, APITimeoutError

        if isinstance(exc, (APIConnectionError, APITimeoutError)):
            raise RuntimeError(
                f"Cannot reach vLLM at {VLLM_BASE_URL}. "
                "Make sure your EC2 g4dn.xlarge instance is running and "
                "serve_model.sh has been executed:\n\n"
                "  ssh -i key.pem ubuntu@<EC2_IP>\n"
                "  screen -r vllm   # or: bash scripts/serve_model.sh\n"
            ) from exc
        raise exc
