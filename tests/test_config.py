from pathlib import Path

import pytest

from ask_py.config import (
    TEMPLATE,
    AgentConfig,
    Config,
    DEFAULT_EXCLUDES,
    WorkspaceConfig,
    config_edit,
    config_init,
    default_config,
    load_config,
)


def test_defaults_when_no_file(tmp_path: Path):
    cfg = load_config(tmp_path / "missing.toml")
    assert cfg == default_config()


def test_partial_overlay_keeps_other_defaults(tmp_path: Path):
    path = tmp_path / "config.toml"
    path.write_text(
        """
        [ollama]
        model = "llama3.1:8b"

        [agent]
        max_steps = 9

        [workspace]
        exclude = ["generated"]
        """
    )
    cfg = load_config(path)
    assert cfg.ollama.model == "llama3.1:8b"
    assert cfg.ollama.base_url == "http://localhost:11434"  # untouched default
    assert cfg.agent.max_steps == 9
    assert cfg.agent.temperature == 0.1  # untouched default
    assert cfg.workspace.exclude == ("generated",)


def test_unknown_keys_are_ignored(tmp_path: Path):
    path = tmp_path / "config.toml"
    path.write_text(
        """
        [ollama]
        model = "llama3.1:8b"
        made_up_field = "whatever"

        [agent]
        num_variants = 3
        """
    )
    cfg = load_config(path)
    assert cfg.ollama.model == "llama3.1:8b"
    assert cfg.agent == AgentConfig()


def test_excludes_merges_defaults_and_extra():
    cfg = Config(workspace=WorkspaceConfig(exclude=("generated", "*.min.js")))
    excludes = cfg.excludes()
    assert set(DEFAULT_EXCLUDES) <= set(excludes)
    assert "generated" in excludes
    assert "*.min.js" in excludes


def test_config_init_writes_template(tmp_path: Path):
    path = tmp_path / "config.toml"
    written = config_init(path)
    assert written == path
    assert path.read_text() == TEMPLATE


def test_config_init_refuses_to_overwrite(tmp_path: Path):
    path = tmp_path / "config.toml"
    config_init(path)
    with pytest.raises(FileExistsError):
        config_init(path)


def test_config_init_force_overwrites(tmp_path: Path):
    path = tmp_path / "config.toml"
    path.write_text("stale")
    config_init(path, force=True)
    assert path.read_text() == TEMPLATE


def test_template_round_trips_to_the_same_defaults(tmp_path: Path):
    path = tmp_path / "config.toml"
    config_init(path)
    assert load_config(path) == default_config()


def test_config_edit_creates_file_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "config.toml"
    monkeypatch.setenv("EDITOR", "true")  # a no-op editor that just exits 0
    config_edit(path)
    assert path.read_text() == TEMPLATE
