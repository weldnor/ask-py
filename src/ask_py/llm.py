"""The Ollama chat model this program drives, and a health check that runs
before an agent loop starts spending tool calls.

`ChatOllama` (from the `langchain-ollama` package) does the actual HTTP
talking to Ollama, including `.bind_tools()` — Ollama's native
OpenAI-compatible tool-calling API — which is what replaces the Go original's
hand-rolled JSON-schema decoding (`pkg/agent`/`pkg/llm/jsonout.go`).
"""

from __future__ import annotations

import ollama
from langchain_ollama import ChatOllama

from .config import OllamaConfig


class OllamaUnavailable(Exception):
    """Ollama is not reachable, or the configured model is not pulled."""


def build_chat_model(cfg: OllamaConfig, *, num_ctx: int, temperature: float) -> ChatOllama:
    return ChatOllama(
        model=cfg.model,
        base_url=cfg.base_url,
        num_ctx=num_ctx,
        temperature=temperature,
        client_kwargs={"timeout": cfg.timeout_seconds},
    )


def check_health(cfg: OllamaConfig) -> None:
    """Fails fast, before any tool calls are spent, when Ollama is down or
    the configured model was never pulled."""
    client = ollama.Client(host=cfg.base_url, timeout=5)
    try:
        response = client.list()
    except ConnectionError as e:
        raise OllamaUnavailable(str(e)) from e
    except Exception as e:  # ollama.ResponseError and the like
        raise OllamaUnavailable(f"Ollama at {cfg.base_url} answered with an error: {e}") from e

    names = {m.model for m in response.models if m.model}
    base_names = {n.split(":")[0] for n in names}
    wanted = cfg.model
    if wanted in names or f"{wanted}:latest" in names or wanted.split(":")[0] in base_names:
        return
    raise OllamaUnavailable(
        f"model {wanted!r} is not pulled; run `ollama pull {wanted}` first."
    )
