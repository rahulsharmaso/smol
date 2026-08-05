import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_loader import ensure_model_file, load_model

logger = logging.getLogger("phi2")

MAX_TOKENS_CAP = 64
DEFAULT_MAX_TOKENS = 32
INSTRUCTION_PROMPT_TEMPLATE = (
    "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
)


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = Field(DEFAULT_MAX_TOKENS, ge=1)
    temperature: float = Field(0.7, ge=0.0, le=2.0)


class GenerateResponse(BaseModel):
    completion: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    model_path = ensure_model_file()
    app.state.model = load_model(model_path)
    yield


app = FastAPI(lifespan=lifespan)
app.state.model = None
inference_lock = threading.Lock()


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
    started_at = time.monotonic()
    logger.info("Starting inference: max_tokens=%s", capped_tokens)
    try:
        # llama.cpp model contexts are not safe for concurrent inference.
        # Serializing requests also avoids native races on a single-CPU CF app.
        with inference_lock:
            result = app.state.model.create_completion(
                prompt=INSTRUCTION_PROMPT_TEMPLATE.format(prompt=request.prompt.strip()),
                max_tokens=capped_tokens,
                temperature=request.temperature,
            )
        completion_text = result["choices"][0]["text"]
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail="inference failed") from exc

    logger.info("Inference completed in %.2f seconds", time.monotonic() - started_at)
    return GenerateResponse(completion=completion_text)
