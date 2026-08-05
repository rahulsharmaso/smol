# Phi-2 on SAP BTP Cloud Foundry Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deploy Microsoft Phi-2 (quantized) as a REST text-generation API on a SAP BTP trial Cloud Foundry org, running inside the confirmed 4GB memory quota, with no authentication.

**Architecture:** A FastAPI app (`app.py`) delegates model download/loading to `model_loader.py`, which fetches a public Q4_K_M GGUF build of Phi-2 from Hugging Face at startup and loads it via `llama-cpp-python`. The app exposes `POST /generate` and `GET /health`, and is pushed to CF via `manifest.yml` using the `python_buildpack`.

**Tech Stack:** Python (buildpack-managed 3.11 on CF), FastAPI, Uvicorn, llama-cpp-python, pytest + httpx for tests.

## Global Constraints

- Total CF memory quota: 4GB (trial org). App instance memory must not exceed 3072M.
- `disk_quota: 2048M` for the app (model file ~1.79GB + Python deps).
- No Docker (`diego_docker` not available on this trial org) — must use `python_buildpack`.
- No Hugging Face token — model source must be a fully public repo:
  `TheBloke/phi-2-GGUF`, file `phi-2.Q4_K_M.gguf`
  (`https://huggingface.co/TheBloke/phi-2-GGUF/resolve/main/phi-2.Q4_K_M.gguf`).
- `max_tokens` on `/generate` is server-capped at 256 regardless of client input.
- `GET /health` must return 200 only once the model has finished loading (used as the CF HTTP health check).
- No authentication in this iteration.
- CF CLI is already authenticated in this environment (`cf target` shows org `341fb731trial`, space `dev`) — deployment steps can run directly via Bash, no manual handoff needed.

---

### Task 1: Model loader — download with retry + load into llama.cpp

**Files:**
- Create: `requirements.txt`
- Create: `requirements-dev.txt`
- Create: `model_loader.py`
- Test: `tests/test_model_loader.py`

**Interfaces:**
- Produces: `model_loader.MODEL_URL: str`, `model_loader.MODEL_PATH: Path`
- Produces: `model_loader.ensure_model_file(path: Path = MODEL_PATH, url: str = MODEL_URL, retries: int = 3, retry_delay: float = 2.0) -> Path` — returns the local path once the file exists (downloading it first if missing), raises `RuntimeError` if all retries fail.
- Produces: `model_loader.load_model(path: Path, n_ctx: int = 1024) -> Any` — returns a `llama_cpp.Llama` instance (or any object with a `.create_completion(prompt, max_tokens, temperature) -> dict` method with a `choices[0]["text"]` field, matching llama-cpp-python's return shape).

- [ ] **Step 1: Create `requirements.txt`**

```
fastapi==0.115.0
uvicorn[standard]==0.32.0
llama-cpp-python==0.3.2
pydantic==2.9.2
```

- [ ] **Step 2: Create `requirements-dev.txt`**

```
-r requirements.txt
pytest==8.3.3
httpx==0.27.2
```

- [ ] **Step 3: Create a virtualenv and install dev dependencies**

Run: `python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt`

This will take a while — `llama-cpp-python` fetches a prebuilt wheel but it's a large package.

- [ ] **Step 4: Write the failing tests for `ensure_model_file`**

Create `tests/test_model_loader.py`:

```python
from pathlib import Path

import pytest

import model_loader


def test_ensure_model_file_skips_download_if_exists(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"already-here")

    result = model_loader.ensure_model_file(path=path, url="http://example.invalid/model.gguf")

    assert result == path
    assert path.read_bytes() == b"already-here"


def test_ensure_model_file_downloads_when_missing(tmp_path, monkeypatch):
    path = tmp_path / "model.gguf"
    calls = []

    def fake_urlretrieve(url, filename):
        calls.append((url, filename))
        Path(filename).write_bytes(b"downloaded")

    monkeypatch.setattr(model_loader.urllib.request, "urlretrieve", fake_urlretrieve)

    result = model_loader.ensure_model_file(path=path, url="http://example.invalid/model.gguf")

    assert result == path
    assert path.read_bytes() == b"downloaded"
    assert len(calls) == 1


def test_ensure_model_file_retries_then_succeeds(tmp_path, monkeypatch):
    path = tmp_path / "model.gguf"
    attempts = {"count": 0}

    def flaky_urlretrieve(url, filename):
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise ConnectionError("network blip")
        Path(filename).write_bytes(b"downloaded")

    monkeypatch.setattr(model_loader.urllib.request, "urlretrieve", flaky_urlretrieve)
    monkeypatch.setattr(model_loader.time, "sleep", lambda _: None)

    result = model_loader.ensure_model_file(
        path=path, url="http://example.invalid/model.gguf", retries=3
    )

    assert result == path
    assert attempts["count"] == 2


def test_ensure_model_file_raises_after_exhausting_retries(tmp_path, monkeypatch):
    path = tmp_path / "model.gguf"

    def always_fails(url, filename):
        raise ConnectionError("down")

    monkeypatch.setattr(model_loader.urllib.request, "urlretrieve", always_fails)
    monkeypatch.setattr(model_loader.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError):
        model_loader.ensure_model_file(
            path=path, url="http://example.invalid/model.gguf", retries=2
        )


def test_load_model_constructs_llama_with_path_and_context(tmp_path, monkeypatch):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"fake")
    captured = {}

    class FakeLlama:
        def __init__(self, model_path, n_ctx):
            captured["model_path"] = model_path
            captured["n_ctx"] = n_ctx

    monkeypatch.setattr(model_loader, "Llama", FakeLlama)

    result = model_loader.load_model(path, n_ctx=1024)

    assert isinstance(result, FakeLlama)
    assert captured["model_path"] == str(path)
    assert captured["n_ctx"] == 1024
```

- [ ] **Step 5: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_model_loader.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'model_loader'`

- [ ] **Step 6: Implement `model_loader.py`**

```python
import time
import urllib.request
from pathlib import Path

from llama_cpp import Llama

MODEL_URL = "https://huggingface.co/TheBloke/phi-2-GGUF/resolve/main/phi-2.Q4_K_M.gguf"
MODEL_PATH = Path("/tmp/phi-2.Q4_K_M.gguf")


def ensure_model_file(
    path: Path = MODEL_PATH,
    url: str = MODEL_URL,
    retries: int = 3,
    retry_delay: float = 2.0,
) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".part")

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            urllib.request.urlretrieve(url, tmp_path)
            tmp_path.rename(path)
            return path
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(retry_delay)

    raise RuntimeError(f"Failed to download model after {retries} attempts") from last_error


def load_model(path: Path, n_ctx: int = 1024) -> Llama:
    return Llama(model_path=str(path), n_ctx=n_ctx)
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_model_loader.py -v`
Expected: 5 passed

- [ ] **Step 8: Commit**

```bash
git add requirements.txt requirements-dev.txt model_loader.py tests/test_model_loader.py
git commit -m "Add model_loader: download-with-retry and llama.cpp loading"
```

---

### Task 2: FastAPI app — /health and /generate

**Files:**
- Create: `app.py`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `model_loader.ensure_model_file() -> Path`, `model_loader.load_model(path: Path, n_ctx: int = 1024) -> Any` (from Task 1). The loaded object must expose `.create_completion(prompt: str, max_tokens: int, temperature: float) -> dict` with `result["choices"][0]["text"]`.
- Produces: `app.app` (FastAPI instance) with routes `GET /health` and `POST /generate`, importable as `app.app` for ASGI serving and for tests.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_app.py`:

```python
from pathlib import Path

from fastapi.testclient import TestClient

import app as app_module


class FakeModel:
    def __init__(self):
        self.last_call = None

    def create_completion(self, prompt, max_tokens, temperature):
        self.last_call = {"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature}
        return {"choices": [{"text": f"echo:{prompt}"}]}


class FailingModel:
    def create_completion(self, prompt, max_tokens, temperature):
        raise RuntimeError("boom")


def make_client(monkeypatch, model):
    monkeypatch.setattr(app_module, "ensure_model_file", lambda: Path("/fake/model.gguf"))
    monkeypatch.setattr(app_module, "load_model", lambda path: model)
    return TestClient(app_module.app)


def test_health_returns_ok_once_model_loaded(monkeypatch):
    client = make_client(monkeypatch, FakeModel())
    with client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_generate_rejects_empty_prompt(monkeypatch):
    client = make_client(monkeypatch, FakeModel())
    with client:
        response = client.post("/generate", json={"prompt": "   "})
    assert response.status_code == 400


def test_generate_caps_max_tokens(monkeypatch):
    model = FakeModel()
    client = make_client(monkeypatch, model)
    with client:
        response = client.post("/generate", json={"prompt": "hello", "max_tokens": 10000})
    assert response.status_code == 200
    assert model.last_call["max_tokens"] == 256


def test_generate_returns_completion(monkeypatch):
    client = make_client(monkeypatch, FakeModel())
    with client:
        response = client.post("/generate", json={"prompt": "hello"})
    assert response.status_code == 200
    assert response.json() == {"completion": "echo:hello"}


def test_generate_returns_500_on_inference_error(monkeypatch):
    client = make_client(monkeypatch, FailingModel())
    with client:
        response = client.post("/generate", json={"prompt": "hello"})
    assert response.status_code == 500
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/pytest tests/test_app.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app'`

- [ ] **Step 3: Implement `app.py`**

```python
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_loader import ensure_model_file, load_model

logger = logging.getLogger("phi2")

MAX_TOKENS_CAP = 256


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 128
    temperature: float = 0.7


class GenerateResponse(BaseModel):
    completion: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    model_path = ensure_model_file()
    app.state.model = load_model(model_path)
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/health")
def health():
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="model not ready")
    return {"status": "ok"}


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest):
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must not be empty")
    if app.state.model is None:
        raise HTTPException(status_code=503, detail="model not ready")

    capped_tokens = min(request.max_tokens, MAX_TOKENS_CAP)
    try:
        result = app.state.model.create_completion(
            prompt=request.prompt,
            max_tokens=capped_tokens,
            temperature=request.temperature,
        )
        completion_text = result["choices"][0]["text"]
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="inference failed") from exc

    return GenerateResponse(completion=completion_text)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/pytest tests/test_app.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add app.py tests/test_app.py
git commit -m "Add FastAPI app with /health and /generate endpoints"
```

---

### Task 3: CF deployment config and push

**Files:**
- Create: `manifest.yml`
- Create: `runtime.txt`

**Interfaces:**
- Consumes: `app.app` (Task 2) as the ASGI target for Uvicorn; `requirements.txt` (Task 1) for buildpack dependency install.

- [ ] **Step 1: Create `runtime.txt`**

```
python-3.11.9
```

- [ ] **Step 2: Create `manifest.yml`**

```yaml
applications:
  - name: phi2-api
    memory: 3072M
    disk_quota: 2048M
    instances: 1
    buildpacks:
      - python_buildpack
    command: uvicorn app:app --host 0.0.0.0 --port $PORT
    health-check-type: http
    health-check-http-endpoint: /health
    timeout: 180
```

- [ ] **Step 3: Verify CF CLI targeting**

Run: `cf target`
Expected: shows `org: 341fb731trial`, `space: dev` (already authenticated).

- [ ] **Step 4: Push the app**

Run: `cf push`
Expected: build succeeds, app starts, health check passes within the 180s timeout. First boot will take several minutes (downloading the 1.79GB model + loading it). Watch with `cf logs phi2-api --recent` if the health check is slow to go green.

- [ ] **Step 5: Verify the deployed health endpoint**

Run: `curl -sf https://$(cf app phi2-api | grep routes | awk '{print $2}')/health`
Expected: `{"status":"ok"}`

- [ ] **Step 6: Verify the deployed generate endpoint**

Run:
```bash
ROUTE=$(cf app phi2-api | grep routes | awk '{print $2}')
curl -s -X POST "https://$ROUTE/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Q: What is the capital of France?\nA:", "max_tokens": 32}'
```
Expected: JSON response with a non-empty `"completion"` field. Response time may be several seconds (CPU inference) — this is expected, not a bug.

- [ ] **Step 7: Check for memory pressure**

Run: `cf logs phi2-api --recent | grep -i -E "memory|oom|kill"`
Expected: no OOM kill messages. If present, the fallback is a smaller quantization (Q3_K/Q2_K) rather than raising memory further (already near the 4GB org ceiling).

- [ ] **Step 8: Commit deployment config**

```bash
git add manifest.yml runtime.txt
git commit -m "Add CF manifest and runtime pin for Phi-2 deployment"
```

---

## Self-Review Notes

- **Spec coverage:** model download+retry (Task 1), model loading (Task 1), `/generate` contract incl. token capping and error handling (Task 2), `/health` readiness semantics (Task 2), manifest memory/disk/health-check config (Task 3), post-deploy verification and OOM fallback guidance (Task 3). Auth, OpenAI-compatible schema, persistent caching, and Docker are explicitly out of scope per the spec and not included here.
- **Type consistency:** `ensure_model_file` and `load_model` signatures in Task 1 match the calls made in Task 2's `app.py` and are monkeypatched identically in both test files. `create_completion` return shape (`choices[0]["text"]`) is consistent between the `FakeModel` test doubles and the real `llama_cpp.Llama` API.
- **No placeholders:** all steps contain complete, runnable code and commands.
