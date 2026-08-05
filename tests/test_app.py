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
    assert model.last_call["max_tokens"] == 64


def test_generate_returns_completion(monkeypatch):
    client = make_client(monkeypatch, FakeModel())
    with client:
        response = client.post("/generate", json={"prompt": "hello"})
    assert response.status_code == 200
    assert response.json() == {
        "completion": "echo:<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    }


def test_generate_formats_instruction_prompt(monkeypatch):
    model = FakeModel()
    client = make_client(monkeypatch, model)
    with client:
        response = client.post("/generate", json={"prompt": "hello"})
    assert response.status_code == 200
    assert model.last_call["prompt"] == (
        "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n"
    )


def test_generate_returns_500_on_inference_error(monkeypatch):
    client = make_client(monkeypatch, FailingModel())
    with client:
        response = client.post("/generate", json={"prompt": "hello"})
    assert response.status_code == 500


def test_health_returns_503_before_model_loaded(monkeypatch):
    monkeypatch.setattr(app_module, "ensure_model_file", lambda: Path("/fake/model.gguf"))
    monkeypatch.setattr(app_module, "load_model", lambda path: FakeModel())
    # Reset model state to None to simulate pre-loaded state (no lifespan run)
    app_module.app.state.model = None
    client = TestClient(app_module.app)
    # Do NOT use context manager to skip lifespan startup
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"detail": "model not ready"}
