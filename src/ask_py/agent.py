"""The step-budgeted tool-calling loop: the model calls a tool, the result
comes back as the next turn, until the model answers directly or a budget
runs out — and even then, the run ends in an answer, not an error.

This is the one piece kept hand-written from the Go original's `pkg/agent`,
because it encodes `ask`'s specific policy (a step budget that still
produces a best-effort answer, a separate malformed-call repair budget, a
final answer written as a clean tool-free turn) that no off-the-shelf ReAct
loop exposes. It is far smaller than `pkg/agent` because `ChatOllama.
bind_tools()` and LangChain's `tool_calls`/`ToolMessage` already handle the
JSON-schema generation, decoding and argument plumbing that `pkg/agent`/
`pkg/llm` had to hand-roll for models with no native tool-calling template.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool

from .config import Config
from .llm import build_chat_model
from .tools import InvalidToolCall, build_tools

if TYPE_CHECKING:
    from .logging_setup import RunLogger


class Stop(Enum):
    """Why the loop ended. The distinction matters to whoever reads the
    answer: it is the difference between an answer, a best effort, and a
    search that never really got going."""

    SATISFIED = "satisfied"  # the model decided it had enough
    BUDGET = "budget"        # max_steps reached with the model still working
    REPAIRS = "repairs"      # too many bad tool calls in a row


@dataclass
class Step:
    """One tool call, kept for the transcript and the log."""

    number: int
    tool: str
    args: dict[str, Any]
    status: str  # ok | repaired | duplicate | failed
    summary: str
    elapsed_ms: float


@dataclass
class Result:
    answer: str
    steps: list[Step]
    stop: Stop

    @property
    def truncated(self) -> bool:
        """An answer written because the loop was cut short, rather than
        because the model decided it had enough."""
        return self.stop is not Stop.SATISFIED


@dataclass
class _EvidenceItem:
    label: str
    text: str
    pinned: bool
    order: int


class _Evidence:
    """Collects tool results and renders them for the final answer prompt,
    trimmed to a character budget.

    Reading a file is something the model asked for by name, so a `read_file`
    result is pinned — kept regardless of cost, the way a deliberate fetch
    should be. Everything else is trimmed oldest-first when the budget runs
    out, since without a ranked search there is no better signal than
    recency for which incidental result still matters.
    """

    def __init__(self, budget: int):
        self._budget = budget
        self._items: list[_EvidenceItem] = []
        self._seen: set[str] = set()

    def add(self, tool_name: str, args: dict[str, Any], text: str, *, pinned: bool) -> None:
        key = f"{tool_name}:{text}"
        if key in self._seen:
            return
        self._seen.add(key)
        self._items.append(_EvidenceItem(
            label=_label(tool_name, args), text=text, pinned=pinned, order=len(self._items),
        ))

    def empty(self) -> bool:
        return not self._items

    def render(self) -> str:
        parts = ["Found:\n"]
        for i, item in enumerate(self._select(), start=1):
            parts.append(f"**[{i}] {item.label}**\n\n```\n{item.text}\n```\n")
        return "\n".join(parts)

    def _select(self) -> list[_EvidenceItem]:
        ranked = sorted(self._items, key=lambda it: (not it.pinned, -it.order))
        spent = 0
        kept: list[_EvidenceItem] = []
        for item in ranked:
            cost = len(item.text) + 64  # the heading costs something too
            if not item.pinned and spent + cost > self._budget and kept:
                continue
            spent += cost
            kept.append(item)
        kept.sort(key=lambda it: it.order)
        return kept


def _label(tool_name: str, args: dict[str, Any]) -> str:
    if not args:
        return tool_name
    rendered = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"{tool_name}({rendered})"


def _signature(name: str, args: dict[str, Any]) -> str:
    """Normalized form of a call, used to notice the model going in circles
    (`Call.Signature()` in the Go original)."""
    parts = [name]
    for key in sorted(args):
        value = str(args[key]).strip().lower()
        if value and value not in ("0", "none"):
            parts.append(f"{key}={value}")
    return "|".join(parts)


def _opening_prompt(tool_names: list[str], max_steps: int) -> str:
    return (
        "You answer questions about a codebase by calling tools that read the "
        "filesystem you have been given. One tool call per turn.\n"
        f"Available tools: {', '.join(tool_names)}.\n"
        f"You have at most {max_steps} tool calls. As soon as the results let you "
        "name the file and function that answer the question, answer directly in "
        "prose instead of calling another tool.\n"
        "Never repeat a call you have already made with the same arguments.\n"
        "Cite file paths and, where you have them, line numbers."
    )


def _answer_prompt(question: str, evidence_text: str, stop: Stop) -> str:
    lines = [
        evidence_text,
        "Answer the question using what is above.",
        "- Name the files, line numbers and functions involved.",
        "- Be concise but complete, and show code where it helps.",
        "- If the code above does not contain the answer, say so plainly.",
        "- Write the answer in the same language the question is written in, "
        "keeping code, file paths and identifiers verbatim.",
    ]
    if stop is Stop.BUDGET:
        lines.append("- You ran out of tool calls, so say what remains uncertain.")
    elif stop is Stop.REPAIRS:
        lines.append("- Your search was cut short, so say what remains uncertain.")
    lines.append(f"\nQuestion: {question}")
    return "\n".join(lines)


def _nothing_found_message(stop: Stop) -> str:
    if stop is Stop.REPAIRS:
        return (
            "The model did not manage to make a usable tool call, so nothing was "
            "gathered. Try rephrasing the question, or raise agent.max_repairs."
        )
    return (
        "I could not find anything in the code relevant to this question. Try a "
        "more specific question, or check that you are in the right directory."
    )


def _print_step(step: Step) -> None:
    args = ", ".join(f"{k}={v!r}" for k, v in step.args.items())
    print(f"  [{step.number}] {step.tool}({args}) -> {step.status}: {step.summary} "
          f"({step.elapsed_ms:.0f}ms)")


def answer(
    question: str,
    root: Path,
    cfg: Config,
    *,
    trace: bool = False,
    run_logger: "RunLogger | None" = None,
) -> Result:
    tools = build_tools(root, cfg.agent, cfg.excludes())
    tools_by_name: dict[str, BaseTool] = {t.name: t for t in tools}

    decide_model = build_chat_model(cfg.ollama, num_ctx=cfg.agent.num_ctx, temperature=cfg.agent.temperature)
    bound = decide_model.bind_tools(tools)
    # The final answer is a separate, tool-free generation at a higher
    # temperature: don't ask a model mid-tool-use for prose, and give the
    # answer itself room to be one (mirrors `defaultAnswerPrompt`'s rationale
    # in the Go original).
    answer_model = build_chat_model(cfg.ollama, num_ctx=cfg.agent.num_ctx, temperature=0.7)

    messages: list[BaseMessage] = [
        SystemMessage(_opening_prompt(list(tools_by_name), cfg.agent.max_steps)),
        HumanMessage(question),
    ]
    evidence = _Evidence(cfg.agent.context_budget)
    attempted: set[str] = set()
    repairs_left = cfg.agent.max_repairs
    steps: list[Step] = []
    stop = Stop.BUDGET

    step_no = 0
    while step_no < cfg.agent.max_steps:
        started = time.monotonic()
        ai_msg: AIMessage = bound.invoke(messages)
        if run_logger:
            run_logger.llm_call(phase="decide", elapsed_ms=(time.monotonic() - started) * 1000, message=ai_msg)
        messages.append(ai_msg)

        if not ai_msg.tool_calls:
            stop = Stop.SATISFIED  # the model answered in prose directly
            break

        call, *extra = ai_msg.tool_calls
        for skipped in extra:
            # A model that asks for several tools in one turn gets one of
            # them run; the schema says one action per turn, so the rest are
            # refused rather than silently dropped (every tool_call needs a
            # matching ToolMessage before the next turn).
            messages.append(ToolMessage(
                "Skipped: only one tool call is allowed per turn.",
                tool_call_id=skipped["id"],
            ))

        step_no += 1  # counted provisionally; a bad-argument repair backs it out below
        step_number = len(steps) + 1

        signature = _signature(call["name"], call["args"])
        if signature in attempted:
            messages.append(ToolMessage(
                "You already made that exact call, and the result has not changed. "
                "Try different arguments, or answer.",
                tool_call_id=call["id"],
            ))
            step = Step(step_number, call["name"], call["args"], "duplicate", "already done", 0.0)
            steps.append(step)
            _report(step, trace=trace, run_logger=run_logger)
            continue
        attempted.add(signature)

        tool_started = time.monotonic()
        tool = tools_by_name.get(call["name"])
        try:
            if tool is None:
                raise InvalidToolCall(
                    f"there is no tool called {call['name']!r}; choose one of "
                    f"{', '.join(tools_by_name)}."
                )
            result_text = tool.invoke(call["args"])
        except InvalidToolCall as e:
            step_no -= 1  # a bad argument is a repair, not a spent step
            step = Step(step_number, call["name"], call["args"], "repaired", str(e),
                        (time.monotonic() - tool_started) * 1000)
            steps.append(step)
            _report(step, trace=trace, run_logger=run_logger)
            if repairs_left <= 0:
                stop = Stop.REPAIRS
                break
            repairs_left -= 1
            messages.append(ToolMessage(f"{e} Try again.", tool_call_id=call["id"]))
            continue
        except Exception as e:  # a tool that failed for its own reasons
            step = Step(step_number, call["name"], call["args"], "failed", str(e),
                        (time.monotonic() - tool_started) * 1000)
            steps.append(step)
            _report(step, trace=trace, run_logger=run_logger)
            messages.append(ToolMessage(f"The {call['name']} call failed: {e}", tool_call_id=call["id"]))
            continue

        evidence.add(call["name"], call["args"], result_text, pinned=call["name"] == "read_file")
        summary = next((line for line in result_text.splitlines() if line.strip()), "")
        step = Step(step_number, call["name"], call["args"], "ok", summary,
                    (time.monotonic() - tool_started) * 1000)
        steps.append(step)
        _report(step, trace=trace, run_logger=run_logger)
        messages.append(ToolMessage(result_text, tool_call_id=call["id"]))

    answer_text = _write_answer(answer_model, question, evidence, stop, run_logger)
    result = Result(answer=answer_text, steps=steps, stop=stop)
    if run_logger:
        run_logger.run_end(result)
    return result


def _report(step: Step, *, trace: bool, run_logger: "RunLogger | None") -> None:
    if run_logger:
        run_logger.tool_call(step)
    if trace:
        _print_step(step)


def _write_answer(model, question: str, evidence: _Evidence, stop: Stop, run_logger: "RunLogger | None") -> str:
    if evidence.empty():
        return _nothing_found_message(stop)

    started = time.monotonic()
    msg = model.invoke([HumanMessage(_answer_prompt(question, evidence.render(), stop))])
    if run_logger:
        run_logger.llm_call(phase="answer", elapsed_ms=(time.monotonic() - started) * 1000, message=msg)
    return msg.content
