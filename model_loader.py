import socket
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


def load_model(path: Path, n_ctx: int = 1024) -> Llama:
    return Llama(model_path=str(path), n_ctx=n_ctx)
