import os
import socket
import time
import urllib.request
from pathlib import Path

from llama_cpp import Llama

MODEL_URL = (
    "https://huggingface.co/mradermacher/SmolLM2-135M-Instruct-GGUF/resolve/main/"
    "SmolLM2-135M-Instruct.Q4_K_M.gguf"
)
MODEL_PATH = Path("/tmp/SmolLM2-135M-Instruct.Q4_K_M.gguf")
MODEL_CONTEXT_SIZE = int(os.getenv("MODEL_CONTEXT_SIZE", "512"))
MODEL_BATCH_SIZE = int(os.getenv("MODEL_BATCH_SIZE", "64"))
MODEL_THREADS = int(os.getenv("MODEL_THREADS", "2"))


def ensure_model_file(
    path: Path = MODEL_PATH,
    url: str = MODEL_URL,
    retries: int = 3,
    retry_delay: float = 2.0,
    timeout: int = 60,
) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".part")

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            old_timeout = socket.getdefaulttimeout()
            try:
                socket.setdefaulttimeout(timeout)
                urllib.request.urlretrieve(url, tmp_path)
            finally:
                socket.setdefaulttimeout(old_timeout)
            tmp_path.rename(path)
            return path
        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(retry_delay)

    raise RuntimeError(f"Failed to download model after {retries} attempts") from last_error


def load_model(
    path: Path,
    n_ctx: int = MODEL_CONTEXT_SIZE,
    n_batch: int = MODEL_BATCH_SIZE,
    n_threads: int = MODEL_THREADS,
) -> Llama:
    """Load a conservative CPU configuration for the Cloud Foundry trial plan."""
    return Llama(
        model_path=str(path),
        n_ctx=n_ctx,
        n_batch=n_batch,
        n_threads=n_threads,
        verbose=False,
    )
