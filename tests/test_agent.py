from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

import ask_py.agent as agent_mod
from ask_py.agent import Stop, answer
from ask_py.config import AgentConfig, Config


class ScriptedChatModel:
    """A fake chat model: `.bind_tools()` returns itself, and `.invoke()`
    replays a scripted list of `AIMessage`s (the last one repeats if invoked
    more times than the script has responses)."""

    def __init__(self, responses: list[AIMessage]):
        self._responses = list(responses)
        self.invocations = 0
        self.last_messages = None

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.last_messages = messages
        index = min(self.invocations, len(self._responses) - 1)
        self.invocations += 1
        return self._responses[index]


def _tool_call(name: str, args: dict, call_id: str = "call-1") -> dict:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "main.py").write_text("def handler():\n    return 1\n")
    return tmp_path


def _patch_models(monkeypatch, decide_model, answer_text="final answer"):
    answer_model = ScriptedChatModel([AIMessage(content=answer_text)])

    def fake_build(cfg, *, num_ctx, temperature):
        return answer_model if temperature == 0.7 else decide_model

    monkeypatch.setattr(agent_mod, "build_chat_model", fake_build)
    return answer_model


def test_satisfied_writes_answer_from_gathered_evidence(repo, monkeypatch):
    decide = ScriptedChatModel([
        AIMessage(content="", tool_calls=[_tool_call("read_file", {"path": "main.py"})]),
        AIMessage(content="ignored: the answer always comes from a separate turn"),
    ])
    answer_model = _patch_models(monkeypatch, decide)

    result = answer("what does handler do?", repo, Config(agent=AgentConfig(max_steps=4, max_repairs=2)))

    assert result.stop is Stop.SATISFIED
    assert not result.truncated
    assert result.answer == "final answer"
    assert [s.status for s in result.steps] == ["ok"]
    assert answer_model.invocations == 1
    assert "main.py" in answer_model.last_messages[0].content


def test_budget_reached_still_answers_and_marks_truncated(repo, monkeypatch):
    # The same call every turn: the first succeeds, the second is refused as
    # a duplicate — either way it counts as a step, so the budget is what
    # ends the loop.
    decide = ScriptedChatModel([
        AIMessage(content="", tool_calls=[_tool_call("read_file", {"path": "main.py"})]),
    ])
    _patch_models(monkeypatch, decide)

    result = answer("what does handler do?", repo, Config(agent=AgentConfig(max_steps=2, max_repairs=2)))

    assert result.stop is Stop.BUDGET
    assert result.truncated
    assert [s.status for s in result.steps] == ["ok", "duplicate"]


def test_bad_argument_is_repaired_then_succeeds(repo, monkeypatch):
    decide = ScriptedChatModel([
        AIMessage(content="", tool_calls=[_tool_call("grep", {"substring": "a"})]),  # too short
        AIMessage(content="", tool_calls=[_tool_call("grep", {"substring": "handler"})]),  # valid
        AIMessage(content="done"),
    ])
    _patch_models(monkeypatch, decide)

    result = answer("does handler exist?", repo, Config(agent=AgentConfig(max_steps=4, max_repairs=2)))

    assert [s.status for s in result.steps] == ["repaired", "ok"]
    assert result.stop is Stop.SATISFIED


def test_repairs_exhausted_stops_and_answers(repo, monkeypatch):
    # Different bad arguments each time: a *repeated* bad call would be
    # refused as a duplicate rather than spend a second repair.
    decide = ScriptedChatModel([
        AIMessage(content="", tool_calls=[_tool_call("grep", {"substring": "a"})]),
        AIMessage(content="", tool_calls=[_tool_call("grep", {"substring": "b"})]),
    ])
    _patch_models(monkeypatch, decide)

    result = answer("...", repo, Config(agent=AgentConfig(max_steps=4, max_repairs=1)))

    assert [s.status for s in result.steps] == ["repaired", "repaired"]
    assert result.stop is Stop.REPAIRS
    assert result.truncated
    assert "did not manage to make a usable tool call" in result.answer


def test_trace_prints_each_step(repo, monkeypatch, capsys):
    decide = ScriptedChatModel([
        AIMessage(content="", tool_calls=[_tool_call("read_file", {"path": "main.py"})]),
        AIMessage(content="done"),
    ])
    _patch_models(monkeypatch, decide)

    answer("what does handler do?", repo, Config(agent=AgentConfig(max_steps=4, max_repairs=2)), trace=True)

    out = capsys.readouterr().out
    assert "read_file" in out
    assert "ok" in out
