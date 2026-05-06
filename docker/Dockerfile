# ─────────────────────────────────────────────────────────────────────────────
# ICD-10 RAG — FastAPI service container
# Does NOT include vLLM (that runs separately on EC2).
# Does NOT include training dependencies (bitsandbytes, peft, trl).
#
# Build:
#   docker build -f docker/Dockerfile -t icd10-rag:latest .
#
# Run:
#   docker run --env-file .env -p 8080:8080 icd10-rag:latest
# ─────────────────────────────────────────────────────────────────────────────
FROM python:3.10-slim AS base

# Build-time deps
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ build-essential git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Install Python dependencies ───────────────────────────────────────────────
COPY requirements.txt .
# Install API-only subset (no training deps, no vllm)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
        transformers==4.40.2 \
        tokenizers==0.19.1 \
        sentencepiece==0.2.0 \
        accelerate==0.30.1 \
        safetensors==0.4.3 \
        pymilvus==2.4.4 \
        "pymilvus[model]==2.4.4" \
        scipy==1.13.1 \
        redis==5.0.6 \
        fastapi==0.111.1 \
        "uvicorn[standard]==0.30.1" \
        pydantic==2.7.4 \
        openai==1.35.3 \
        httpx==0.27.0 \
        datasets==2.20.0 \
        numpy==1.26.4 \
        python-dotenv==1.0.1 \
        huggingface_hub==0.23.4 \
        tqdm==4.66.4

# ── Copy source ───────────────────────────────────────────────────────────────
COPY src/ ./src/
COPY bm25_model/ ./bm25_model/

# Non-root user
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"

CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
