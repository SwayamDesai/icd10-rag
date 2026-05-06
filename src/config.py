"""
Central configuration — all env vars and constants loaded from .env.
Import this module first in every other src/ file.
"""
import logging
import os
from typing import Final

from dotenv import load_dotenv

load_dotenv()

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def _require(key: str) -> str:
    val = os.getenv(key)
    if not val:
        raise EnvironmentError(
            f"Required env var '{key}' is missing. Copy .env.example → .env and fill it in."
        )
    return val


def _optional(key: str, default: str) -> str:
    return os.getenv(key, default)


# ── Milvus / Zilliz Cloud ──────────────────────────────────────────────────────
MILVUS_URI: Final[str] = _require("MILVUS_URI")
MILVUS_TOKEN: Final[str] = _require("MILVUS_TOKEN")
COLLECTION_NAME: Final[str] = "icd10_codes"
EMBEDDING_DIM: Final[int] = 768
MILVUS_NLIST: Final[int] = 1024
MILVUS_NPROBE: Final[int] = 16

# ── Redis / ElastiCache ────────────────────────────────────────────────────────
REDIS_HOST: Final[str] = _require("REDIS_HOST")
REDIS_PORT: Final[int] = int(_optional("REDIS_PORT", "6379"))
REDIS_PASSWORD: Final[str] = _optional("REDIS_PASSWORD", "")
REDIS_TLS: Final[bool] = _optional("REDIS_TLS", "true").lower() == "true"
CACHE_INDEX_NAME: Final[str] = "icd10_semantic_cache"
CACHE_SIMILARITY_THRESHOLD: Final[float] = 0.92
CACHE_TTL_SECONDS: Final[int] = 86_400 * 7   # 7 days

# ── vLLM / EC2 ────────────────────────────────────────────────────────────────
VLLM_HOST: Final[str] = _optional("VLLM_HOST", "localhost")
VLLM_PORT: Final[int] = int(_optional("VLLM_PORT", "8000"))
VLLM_BASE_URL: Final[str] = f"http://{VLLM_HOST}:{VLLM_PORT}/v1"
VLLM_MODEL_NAME: Final[str] = _optional("VLLM_MODEL_NAME", "finetuned-icd10")
VLLM_TIMEOUT_SECONDS: Final[int] = 60
VLLM_MAX_TOKENS: Final[int] = 32
VLLM_TEMPERATURE: Final[float] = 0.0

# ── Models ────────────────────────────────────────────────────────────────────
MEDCPT_QUERY_ENCODER: Final[str] = "ncbi/MedCPT-Query-Encoder"
MEDCPT_ARTICLE_ENCODER: Final[str] = "ncbi/MedCPT-Article-Encoder"
MEDCPT_CROSS_ENCODER: Final[str] = "ncbi/MedCPT-Cross-Encoder"
BASE_LLM: Final[str] = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
FINETUNED_MODEL_PATH: Final[str] = "./finetuned-model"
BM25_MODEL_PATH: Final[str] = "./bm25_model"

# ── Retrieval ─────────────────────────────────────────────────────────────────
HYBRID_ALPHA: Final[float] = 0.5      # dense weight; (1-alpha) = sparse weight
TOP_K_RETRIEVE: Final[int] = 50
TOP_K_RERANK: Final[int] = 5

# ── Dataset ───────────────────────────────────────────────────────────────────
MEDSYNTH_DATASET: Final[str] = "Ahmad0067/MedSynth"
ICD10_DATASET: Final[str] = "awacke1/ICD10-Clinical-Terminology"
TRAIN_SIZE: Final[int] = 8_000
EVAL_SIZE: Final[int] = 1_000
DATASET_DIR: Final[str] = "./dataset"

# ── QLoRA ─────────────────────────────────────────────────────────────────────
LORA_R: Final[int] = 16
LORA_ALPHA: Final[int] = 32
LORA_DROPOUT: Final[float] = 0.05
LORA_TARGET_MODULES: Final[list] = ["q_proj", "v_proj"]
TRAIN_EPOCHS: Final[int] = 3
TRAIN_BATCH_SIZE: Final[int] = 4
GRAD_ACCUM_STEPS: Final[int] = 4
LEARNING_RATE: Final[float] = 2e-4
CHECKPOINT_DIR: Final[str] = "./checkpoints"
CHECKPOINT_STEPS: Final[int] = 100

# ── Prompts ───────────────────────────────────────────────────────────────────
SYSTEM_PROMPT: Final[str] = (
    "You are a clinical ICD-10 coding assistant. "
    "You must select the single most appropriate ICD-10 code from the provided candidates. "
    "Only return the code itself, nothing else. "
    "Do not generate a code that is not in the provided list."
)

USER_PROMPT_TEMPLATE: Final[str] = (
    "Clinical Note: {note}\n\n"
    "Candidate ICD-10 codes:\n{candidates}\n\n"
    "Return only the single most appropriate code."
)

# Alpaca-format inference prompt — matches the training distribution.
# The fine-tuned model was trained on this exact format, so inference must use it too.
INFERENCE_PROMPT_TEMPLATE: Final[str] = (
    "### Instruction:\n"
    "Given the following clinical note, identify the correct ICD-10 code "
    "from these candidates:\n{candidates}\n\n"
    "### Input:\n{note}\n\n"
    "### Response:\n"
)

FINETUNE_INSTRUCTION_TEMPLATE: Final[str] = (
    "### Instruction:\nGiven the following clinical note, identify the correct ICD-10 code.\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)
