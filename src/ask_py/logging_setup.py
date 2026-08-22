"""A structured, append-only log of every run: one JSON object per line in
`~/.ask-py/ask.log`, meant to be mined later to retune the agent's
parameters (`max_steps`, `num_ctx`, `temperature`, `context_budget`, ...) —
the equivalent of the Go original's `~/.ask/ask.log`, but JSON Lines instead
of prose so it can actually be aggregated afterwards.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import LOG_PATH

if TYPE_CHECKING:
    from .agent import Result, Step

_LOGGER_NAME = "ask_py.run"


def _file_logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    # This logger only ever writes structured lines to its own file; letting
    # them propagate to the root logger would print JSON to stderr too.
    logger.propagate = False
    if not any(isinstance(h, logging.handlers.RotatingFileHandler) for h in logger.handlers):
        handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=10_000_000, backupCount=3, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger


class RunLogger:
    """Appends one JSON line per event of a single `ask` run."""

    def __init__(self, path: Path | None = None):
        self._logger = _file_logger(path or LOG_PATH)
        self._run_id = f"{int(time.time() * 1000):x}"
        self._started = time.monotonic()

    def _emit(self, event: str, **fields: Any) -> None:
        record = {"ts": round(time.time(), 3), "run": self._run_id, "event": event, **fields}
        self._logger.info(json.dumps(record, default=str, ensure_ascii=False))

    def run_start(self, *, question: str, root: str, config: dict) -> None:
        self._emit("run_start", question=question, root=root, config=config)

    def llm_call(self, *, phase: str, elapsed_ms: float, message: Any) -> None:
        """phase is "decide" (a tool-choosing turn) or "answer" (the final,
        tool-free generation). Token counts come through when Ollama reports
        them (`prompt_eval_count`/`eval_count`), which `ChatOllama` surfaces
        as `usage_metadata`."""
        usage = getattr(message, "usage_metadata", None) or {}
        self._emit(
            "llm_call",
            phase=phase,
            elapsed_ms=round(elapsed_ms, 1),
            response_chars=len(message.content or ""),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )

    def tool_call(self, step: "Step") -> None:
        self._emit(
            "tool_call",
            step=step.number,
            tool=step.tool,
            args=step.args,
            status=step.status,
            summary=step.summary,
            elapsed_ms=round(step.elapsed_ms, 1),
        )

    def run_end(self, result: "Result") -> None:
        self._emit(
            "run_end",
            stop=result.stop.value,
            truncated=result.truncated,
            steps=len(result.steps),
            elapsed_ms=round((time.monotonic() - self._started) * 1000, 1),
            answer_chars=len(result.answer),
        )
