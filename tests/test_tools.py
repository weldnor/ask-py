from pathlib import Path

import pytest

from ask_py.config import DEFAULT_EXCLUDES, AgentConfig
from ask_py.tools import InvalidToolCall, build_tools


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text(
        "\n".join(f"line {i}" for i in range(1, 11)) + "\ndef handler():\n    return 42\n"
    )
    (tmp_path / "src" / "util.py").write_text("def helper():\n    pass\n")
    (tmp_path / "README.md").write_text("hello world\n")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("should never show up\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("var x = handler;\n")
    (tmp_path / "binary.dat").write_bytes(b"\x00\x01\x02binary")
    return tmp_path


def _tools(root: Path, **agent_overrides):
    cfg = AgentConfig(**agent_overrides)
    tools = build_tools(root, cfg, DEFAULT_EXCLUDES)
    return {t.name: t for t in tools}


def test_list_dir_skips_excluded_and_shows_children(repo: Path):
    tools = _tools(repo)
    out = tools["list_dir"].invoke({"path": "."})
    assert "src/" in out
    assert "README.md" in out
    assert ".git" not in out
    assert "node_modules" not in out


def test_list_dir_rejects_escaping_path(repo: Path):
    tools = _tools(repo)
    with pytest.raises(InvalidToolCall):
        tools["list_dir"].invoke({"path": "../outside"})


def test_list_dir_rejects_non_directory(repo: Path):
    tools = _tools(repo)
    with pytest.raises(InvalidToolCall):
        tools["list_dir"].invoke({"path": "README.md"})


def test_tree_lists_recursively_and_skips_excluded(repo: Path):
    tools = _tools(repo)
    out = tools["tree"].invoke({"path": "."})
    assert "src/main.py" in out
    assert "src/util.py" in out
    assert ".git/config" not in out
    assert "node_modules/pkg.js" not in out


def test_find_matches_substring_case_insensitively(repo: Path):
    tools = _tools(repo)
    out = tools["find"].invoke({"name": "MAIN"})
    assert "src/main.py" in out


def test_find_reports_no_matches_without_raising(repo: Path):
    tools = _tools(repo)
    out = tools["find"].invoke({"name": "zzz_nope"})
    assert "matched no file path" in out


def test_find_rejects_too_short_substring(repo: Path):
    tools = _tools(repo)
    with pytest.raises(InvalidToolCall):
        tools["find"].invoke({"name": "a"})


def test_grep_finds_literal_text_and_excludes_binary_and_ignored_dirs(repo: Path):
    tools = _tools(repo)
    out = tools["grep"].invoke({"substring": "handler"})
    assert "src/main.py:" in out
    assert "def handler" in out
    assert "node_modules" not in out


def test_grep_reports_no_matches_without_raising(repo: Path):
    tools = _tools(repo)
    out = tools["grep"].invoke({"substring": "does-not-exist-anywhere"})
    assert "found nothing" in out


def test_grep_caps_reported_matches_but_states_true_total(repo: Path):
    (repo / "many.py").write_text("\n".join(f"needle {i}" for i in range(10)))
    tools = _tools(repo, max_grep_matches=3)
    out = tools["grep"].invoke({"substring": "needle"})
    assert "found 10 matching lines" in out
    assert "first 3 are listed" in out


def test_read_file_numbers_lines_and_reports_the_rest(repo: Path):
    tools = _tools(repo, max_read_lines=5)
    out = tools["read_file"].invoke({"path": "src/main.py"})
    assert "src/main.py lines 1-5:" in out
    assert "    1 | line 1" in out
    assert "more lines not shown" in out


def test_read_file_rejects_missing_file(repo: Path):
    tools = _tools(repo)
    with pytest.raises(InvalidToolCall):
        tools["read_file"].invoke({"path": "nope.py"})


def test_read_file_rejects_directory(repo: Path):
    tools = _tools(repo)
    with pytest.raises(InvalidToolCall):
        tools["read_file"].invoke({"path": "src"})


def test_read_file_rejects_binary(repo: Path):
    tools = _tools(repo)
    with pytest.raises(InvalidToolCall):
        tools["read_file"].invoke({"path": "binary.dat"})


def test_read_file_rejects_escaping_path(repo: Path):
    tools = _tools(repo)
    with pytest.raises(InvalidToolCall):
        tools["read_file"].invoke({"path": "../../etc/passwd"})
