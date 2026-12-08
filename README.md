# SmolLM API Demo

A lightweight FastAPI service for text generation with **SmolLM2-135M-Instruct** and `llama.cpp`, designed to run on SAP BTP Cloud Foundry.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

The model is downloaded automatically on first startup.

## API

Health check:

```bash
curl http://localhost:8000/health
```

Generate text:

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain cloud computing in one sentence.","max_tokens":64,"temperature":0.7}'
```

`max_tokens` is capped at 64 for reliable CPU execution.

## Deploy to Cloud Foundry

```bash
cf push
```

The deployment configuration is in [`manifest.yml`](manifest.yml).
