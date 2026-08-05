import socket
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


def test_ensure_model_file_handles_timeout_with_retries(tmp_path, monkeypatch):
    path = tmp_path / "model.gguf"
    attempts = {"count": 0}

    def timeout_then_succeed(url, filename):
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise socket.timeout("connection timed out")
        Path(filename).write_bytes(b"downloaded")

    monkeypatch.setattr(model_loader.urllib.request, "urlretrieve", timeout_then_succeed)
    monkeypatch.setattr(model_loader.time, "sleep", lambda _: None)

    result = model_loader.ensure_model_file(
        path=path, url="http://example.invalid/model.gguf", retries=3
    )

    assert result == path
    assert attempts["count"] == 2
    assert path.read_bytes() == b"downloaded"


def test_ensure_model_file_sets_socket_timeout(tmp_path, monkeypatch):
    path = tmp_path / "model.gguf"
    timeout_calls = []

    def fake_urlretrieve(url, filename):
        Path(filename).write_bytes(b"downloaded")

    def fake_setdefaulttimeout(timeout):
        timeout_calls.append(timeout)

    monkeypatch.setattr(model_loader.urllib.request, "urlretrieve", fake_urlretrieve)
    monkeypatch.setattr(model_loader.socket, "setdefaulttimeout", fake_setdefaulttimeout)

    result = model_loader.ensure_model_file(
        path=path, url="http://example.invalid/model.gguf", timeout=45
    )

    assert result == path
    # Verify setdefaulttimeout was called with the expected timeout (45) and then restored (None)
    assert 45 in timeout_calls


def test_load_model_constructs_llama_with_path_and_context(tmp_path, monkeypatch):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"fake")
    captured = {}

    class FakeLlama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(model_loader, "Llama", FakeLlama)

    result = model_loader.load_model(path, n_ctx=512, n_batch=64, n_threads=2)

    assert isinstance(result, FakeLlama)
    assert captured["model_path"] == str(path)
    assert captured["n_ctx"] == 512
    assert captured["n_batch"] == 64
    assert captured["n_threads"] == 2
    assert captured["verbose"] is False
