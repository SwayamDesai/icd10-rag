# ICD-10 RAG — Clinical Coding via Retrieval-Augmented Generation

End-to-end production-style system that maps free-text clinical notes to ICD-10-CM diagnosis codes. Hybrid sparse+dense retrieval over **72,750 codes**, cross-encoder reranking, and a **QLoRA fine-tuned Llama-3.2-3B** served via vLLM on AWS.

```
┌───────────────────────────────────────────────────────────────────────┐
│                       ICD-10 RAG Pipeline                            │
└───────────────────────────────────────────────────────────────────────┘

  Clinical Note (SOAP-format)
        │
        ▼
  ┌─────────────────────────┐
  │  extract_diagnosis()    │  Pull only the Diagnosis/Assessment block
  └────────────┬────────────┘  (lifts recall@5 from 50% → 64%)
               │
               ▼
  ┌─────────────────────────┐
  │  MedCPT Query Encoder   │  ncbi/MedCPT-Query-Encoder → 768-d vector
  └────────────┬────────────┘
               │
               ▼
  ┌─────────────────────────┐    ┌────────────────────────────────┐
  │   Redis Stack HNSW      │───►│  Cache HIT → return cached     │
  │   semantic cache        │    │  code in <50 ms                │
  │   (cos sim ≥ 0.92)      │    └────────────────────────────────┘
  └────────────┬────────────┘
               │ MISS
               ▼
  ┌──────────────────────────────────────────┐
  │  Milvus Hybrid Search (Zilliz Cloud)     │◄── 72,750 ICD-10 codes
  │  BM25 (sparse) + MedCPT (dense), α=0.5   │    indexed with both
  │  → Top-50 candidates                     │    vector types
  └────────────┬─────────────────────────────┘
               │
               ▼
  ┌──────────────────────────────────────────┐
  │  MedCPT Cross-Encoder Reranker           │
  │  → Top-5 candidates                      │
  └────────────┬─────────────────────────────┘
               │
               ▼
  ┌──────────────────────────────────────────┐
  │  Llama-3.2-3B-Instruct (QLoRA fine-tune) │  Served via vLLM 0.7.3
  │  Alpaca prompt + 5 candidates            │  on EC2 g4dn.xlarge
  └────────────┬─────────────────────────────┘
               │
               ▼
        ICD-10 code + confidence
               │
               └──► Persist to Redis cache
```

---

## Tech stack

| Layer | Choice | Why |
|-------|--------|-----|
| Vector DB | **Zilliz Cloud (Milvus)** — serverless free tier | Native hybrid search (sparse + dense in one query), zero ops |
| Dense embedder | **MedCPT Article Encoder** (documents) / **Query Encoder** (queries) | Bi-encoder trained on biomedical literature; 768-d |
| Sparse retrieval | **BM25** via `pymilvus.model.sparse` | Catches rare clinical terms dense vectors miss |
| Reranker | **MedCPT Cross-Encoder** | Joint scoring of (query, candidate) — better than dot product |
| LLM | **Llama-3.2-3B-Instruct** + QLoRA (r=16, NF4 4-bit) | Fits on a free Colab T4 for fine-tuning, on a $0.53/hr T4 for serving |
| Inference server | **vLLM 0.7.3** in Docker | OpenAI-compatible API, paged-attention KV cache, 14× batched throughput |
| Semantic cache | **Redis Stack** (HNSW vector index) | Self-hosted on the same EC2 — saves $90/mo vs ElastiCache Enterprise |
| API | **FastAPI** | Async, type-safe via Pydantic, OpenAPI docs auto-generated |
| Compute | **AWS EC2 g4dn.xlarge** (1× T4 GPU) | Cheapest GPU instance that runs Llama-3.2-3B at fp16 |

---

## Repo layout

```
.
├── src/
│   ├── app.py          FastAPI app — POST /predict, GET /health, POST /feedback
│   ├── retrieval.py    Milvus hybrid search + cross-encoder rerank + diagnosis extractor
│   ├── inference.py    vLLM client (OpenAI-compatible, completions API + Alpaca prompt)
│   ├── cache.py        Redis Stack HNSW semantic cache (graceful no-op fallback)
│   └── config.py       Centralised config — all secrets via .env
├── scripts/
│   ├── prepare_dataset.py        Download MedSynth → train.jsonl + eval.jsonl
│   ├── build_vector_store.py     Index 72,750 ICD-10 codes into Milvus
│   ├── update_vector_store.py    Incremental updates (cron-friendly)
│   ├── test_retrieval.py         Standalone retrieval sanity test (no LLM)
│   ├── evaluate.py               Full eval — context recall + accuracy + RAGAS
│   ├── finetune.py               QLoRA fine-tune (local-GPU path)
│   ├── setup_ec2.sh              One-shot EC2 bootstrap (Docker + Redis + vLLM)
│   ├── serve_model.sh            Launch vLLM with the right flags
│   ├── ec2_start.sh / ec2_stop.sh   Lifecycle helpers
├── notebooks/
│   └── finetune_colab.ipynb      Free Colab T4 fine-tuning (recommended path)
├── docker/Dockerfile     FastAPI service container (no vLLM, no training deps)
├── requirements.txt
└── .env.example
```

---

## Quick start (read-only — verify it runs against existing infra)

```bash
git clone https://github.com/SwayamDesai/icd10-rag.git
cd icd10-rag

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install "pymilvus[model]"

cp .env.example .env
# Fill in MILVUS_URI, MILVUS_TOKEN, REDIS_*, VLLM_HOST.
# (See "Provisioning cloud services" below if starting from zero.)

uvicorn src.app:app --host 0.0.0.0 --port 8080
```

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"note": "Patient with type 2 diabetes mellitus and proliferative diabetic retinopathy with macular edema, bilateral."}'
```

Expected response:
```json
{
  "icd10_code": "E113513",
  "description": "Type 2 diabetes mellitus with proliferative diabetic retinopathy with macular edema, bilateral",
  "confidence": 0.95,
  "cache_hit": false,
  "latency_ms": 2412.0,
  "candidates": [...]
}
```

---

## Provisioning cloud services (zero → live)

### 1. Zilliz Cloud (Milvus)

1. [cloud.zilliz.com](https://cloud.zilliz.com) → **Start Free** → create a serverless cluster.
2. Copy `Public Endpoint` → `MILVUS_URI` and `API Key` → `MILVUS_TOKEN` in `.env`.

### 2. AWS EC2 (vLLM + Redis on one box)

```
Instance:    g4dn.xlarge (1× T4, $0.526/hr)
AMI:         Deep Learning OSS Nvidia Driver AMI GPU PyTorch (Ubuntu 22.04)
Storage:     100 GB gp3
Inbound:     22 (SSH), 8000 (vLLM), 6379 (Redis)  — restrict to your IP
```

After launch:
```bash
ssh -i key.pem ubuntu@<EC2_IP>
scp -i key.pem scripts/setup_ec2.sh ubuntu@<EC2_IP>:~/
bash ~/setup_ec2.sh
```

`setup_ec2.sh` installs Docker, starts Redis Stack with a generated password, prints the `.env` lines to copy locally.

### 3. Build the vector store

One-shot — populates Milvus with 72,750 codes + dense (MedCPT Article) + sparse (BM25) vectors:

```bash
python scripts/build_vector_store.py
```

Takes ~20 min on GPU, ~2 hours on CPU. The fitted BM25 model is saved to `./bm25_model/` for query-time use.

### 4. Fine-tune Llama-3.2-3B (Colab T4, free)

```bash
python scripts/prepare_dataset.py     # downloads MedSynth → 8k train, 1k eval
```

Open [`notebooks/finetune_colab.ipynb`](notebooks/finetune_colab.ipynb) in Colab → set runtime to T4 GPU → run all cells. The notebook uses [Unsloth](https://github.com/unslothai/unsloth) for ~2× faster training and saves checkpoints to Google Drive every 100 steps (resumes after disconnects).

Output: `MyDrive/icd10_rag/finetuned-model/` — a merged 16-bit model (~6.4 GB).

### 5. Serve the model

Download the merged model onto EC2 (use `gdown` from the Colab folder shared link), then launch vLLM in Docker:

```bash
docker run -d --runtime nvidia --gpus all \
  -v $HOME/finetuned-model:/model \
  -p 8000:8000 --ipc=host \
  --restart unless-stopped --name vllm-icd10 \
  vllm/vllm-openai:v0.7.3 \
  --model /model --served-model-name finetuned-icd10 \
  --dtype float16 --max-model-len 2048 \
  --gpu-memory-utilization 0.90 --disable-log-requests
```

Verify:
```bash
curl http://<EC2_IP>:8000/v1/models
```

### 6. Run the FastAPI app

```bash
uvicorn src.app:app --host 0.0.0.0 --port 8080
```

---

## Evaluation

```bash
python scripts/evaluate.py --skip-ragas               # full pipeline
python scripts/evaluate.py --limit 100 --skip-ragas   # quick smoke test
python scripts/evaluate.py --retrieval-only           # no vLLM needed
```

Metrics produced:

| Metric | What it measures |
|--------|------------------|
| `context_recall_pre`  | True code in top-50 (Milvus retrieval) |
| `context_recall_post` | True code in top-5 (after cross-encoder rerank) |
| `end_to_end_accuracy` | LLM picked the exact correct code |
| `ragas_faithfulness`  | Optional, requires `OPENAI_API_KEY`. LLM-judged "is the answer grounded in the context" |

Results saved to `evaluation/results.json` — per-example detail plus aggregate summary.

---

## Cost & lifecycle

| Item | Hourly | When | Monthly est. |
|------|--------|------|--------------|
| EC2 g4dn.xlarge (vLLM + Redis) | $0.526 | running | — |
| EBS gp3 100 GB | — | always | ~$8 |
| Zilliz serverless | $0 | always | $0 |
| Data transfer | — | rare | ~$1 |

**Stop the EC2 instance when not in use:**
```bash
bash scripts/ec2_stop.sh    # stops compute charges, EBS still ~$0.27/day
bash scripts/ec2_start.sh   # restarts with a new public IP
```

A reasonable budget for an end-to-end demo (build + tune + eval) is under **$5** total in EC2 time.

---

## Design decisions worth defending in an interview

- **Diagnosis extraction before encoding** — clinical notes are 1000+ words of SOAP boilerplate; ICD-10 descriptions are 5-10 word phrases. Extracting the Assessment/Diagnosis block before the MedCPT encoder lifts retrieval recall@5 from 50% → 64% on a 50-sample test, with no model changes.
- **Hybrid search instead of pure dense** — BM25 catches rare clinical terms (e.g. "dysthymic", "nephrotic") that dense models miss; dense catches semantic paraphrases. Weighted fusion (α=0.5) outperforms either alone.
- **Article encoder for documents, Query encoder for queries** — MedCPT is a bi-encoder system. Using the same encoder for both halves of the retrieval pair degrades quality; many open-source RAG implementations get this wrong.
- **vLLM in Docker, not pip** — pinning vLLM 0.7.3 via the official Docker image avoids the CUDA driver / PyTorch / transformers version compatibility hell on the AWS Deep Learning AMI.
- **Self-hosted Redis Stack on the same EC2** — vector caching needs RediSearch, which standard ElastiCache lacks. ElastiCache Enterprise / Serverless costs $90+/mo. A Redis Stack Docker container on the existing g4dn.xlarge is free and uses ~50 MB of RAM.
- **Alpaca prompt format at inference** — the model was QLoRA-fine-tuned on `### Instruction: ... ### Input: ... ### Response:` Alpaca format. Using `chat.completions` would wrap prompts in Llama-3 chat tokens the model has never seen during fine-tuning. Using the raw `completions` API with the training prompt format keeps inference distribution-aligned with training.

---

## Datasets & models used

- **ICD-10 codes**: [`awacke1/ICD10-Clinical-Terminology`](https://huggingface.co/datasets/awacke1/ICD10-Clinical-Terminology) — 72,750 ICD-10-CM codes
- **Training data**: [`Ahmad0067/MedSynth`](https://huggingface.co/datasets/Ahmad0067/MedSynth) — synthetic clinical notes labelled with ICD-10 codes
- **Embeddings**: [`ncbi/MedCPT-Article-Encoder`](https://huggingface.co/ncbi/MedCPT-Article-Encoder) and [`ncbi/MedCPT-Query-Encoder`](https://huggingface.co/ncbi/MedCPT-Query-Encoder)
- **Reranker**: [`ncbi/MedCPT-Cross-Encoder`](https://huggingface.co/ncbi/MedCPT-Cross-Encoder)
- **Base LLM**: [`unsloth/Llama-3.2-3B-Instruct-bnb-4bit`](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-bnb-4bit) (pre-quantised, fits Colab T4)

---

## License

MIT — use freely. This system is a research/educational reference; **not validated for clinical use**.
