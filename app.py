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
app.state.model = None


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
