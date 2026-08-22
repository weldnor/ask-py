"""ask-py configuration.

Deliberately small compared to the Go original's `internal/config`: there is
no index to tune (no `search`/`parser`/`database` sections, no embedding
model, no fusion weights) because there is no RAG here at all — the agent
reads the live filesystem instead of a pre-built index.

Every field has a default, the config file is entirely optional, and there
are no CLI flags that override individual values: the TOML file is the one
place these live.
"""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

CONFIG_DIR = Path.home() / ".ask-py"
CONFIG_PATH = CONFIG_DIR / "config.toml"
LOG_PATH = CONFIG_DIR / "ask.log"

# Directories and file-name patterns skipped by every tool that walks the
# filesystem (ls, tree, find, grep). fnmatch patterns, so a plain name like
# ".git" matches literally and a wildcard like "*.min.js" also works.
DEFAULT_EXCLUDES: tuple[str, ...] = (
    ".git", ".hg", ".svn", ".idea", ".vscode", ".venv", "__pycache__",
    ".gradle", "node_modules", "vendor", "dist", "build", "target",
)


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    # Must be a model Ollama reports tool-calling support for.
    model: str = "qwen2.5-coder:7b"
    timeout_seconds: int = 300


@dataclass(frozen=True)
class AgentConfig:
    # Tool calls one question may cost. Reaching the limit is not an error:
    # the answer is written from what was gathered and marked incomplete.
    max_steps: int = 4
    # Bad tool calls handed back to the model with an explanation before the
    # loop gives up on that step.
    max_repairs: int = 2
    # Characters of gathered text the answer prompt may carry. Ollama
    # truncates a prompt past the context window silently rather than
    # rejecting it, so this is a real limit, not a hint.
    context_budget: int = 24000
    # Lines one `read_file` call returns.
    max_read_lines: int = 200
    # Matching lines one `grep` call reports. The true total is always
    # stated, even when the list shown is cut.
    max_grep_matches: int = 60
    # Context window the model is loaded with.
    num_ctx: int = 8192
    # Temperature for the turns that choose a tool. The final answer always
    # runs at 0.7 — picking a tool is not a creative act.
    temperature: float = 0.1


@dataclass(frozen=True)
class WorkspaceConfig:
    # Extra names/patterns to skip, added to DEFAULT_EXCLUDES.
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class Config:
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)

    def excludes(self) -> list[str]:
        """The full exclude list: the built-in defaults plus whatever the
        config file added, in order, without duplicates."""
        return list(dict.fromkeys((*DEFAULT_EXCLUDES, *self.workspace.exclude)))


# The template `ask config init` writes out, and what a human reads to see
# every field and what it does. Kept as a plain string (rather than a
# generated dump of Config's defaults) because tomllib only *reads* TOML —
# writing back out means either shipping our own serializer or a template,
# and a template can carry the comments that make the file self-documenting.
TEMPLATE = """\
# ask-py configuration. Every key here is optional; a missing file or a
# missing key falls back to the default shown.

[ollama]
base_url = "http://localhost:11434"
model = "qwen2.5-coder:7b"   # must support Ollama's tool-calling API
timeout_seconds = 300

[agent]
# Tool calls one question may cost. Reaching the limit is not an error: the
# answer is written from what was gathered so far and marked incomplete.
max_steps = 4
# Bad tool calls handed back to the model with an explanation before the
# loop gives up on that step.
max_repairs = 2
# Characters of gathered text the final answer prompt may carry. Ollama
# truncates a prompt past the context window silently, so this is a real
# limit, not a hint. Raise it together with num_ctx.
context_budget = 24000
# Lines one `read_file` call returns.
max_read_lines = 200
# Matching lines one `grep` call reports. The true total is always stated,
# even when the list shown is cut.
max_grep_matches = 60
# Context window the model is loaded with.
num_ctx = 8192
# Temperature for the turns that choose a tool. The final answer always
# runs at 0.7 - picking a tool is not a creative act.
temperature = 0.1

[workspace]
# Extra names/patterns to skip, on top of the built-in list (.git, .hg,
# .svn, .idea, .vscode, .venv, __pycache__, .gradle, node_modules, vendor,
# dist, build, target).
exclude = []
"""


def default_config() -> Config:
    return Config()


def load_config(path: Path | None = None) -> Config:
    """Loads the config file at `path` (default `~/.ask-py/config.toml`),
    overlaid on the defaults. A missing file is the normal case and simply
    leaves the defaults in place."""
    path = path or CONFIG_PATH
    try:
        data = tomllib.loads(path.read_text())
    except FileNotFoundError:
        return default_config()

    cfg = default_config()
    ollama = replace(cfg.ollama, **_known_fields(data.get("ollama", {}), OllamaConfig))
    agent = replace(cfg.agent, **_known_fields(data.get("agent", {}), AgentConfig))
    exclude = tuple(data.get("workspace", {}).get("exclude", ()))
    workspace = replace(cfg.workspace, exclude=exclude)
    return Config(ollama=ollama, agent=agent, workspace=workspace)


def _known_fields(data: dict, cls: type) -> dict:
    """Keeps only the keys `cls` actually declares, so an unrecognized key in
    the config file is ignored instead of raising."""
    names = {f.name for f in dataclasses.fields(cls)}
    return {key: value for key, value in data.items() if key in names}


def config_init(path: Path | None = None, *, force: bool = False) -> Path:
    """Writes the default config template to `path`
    (default `~/.ask-py/config.toml`). Refuses to overwrite an existing file
    unless `force` is set."""
    path = path or CONFIG_PATH
    if path.exists() and not force:
        raise FileExistsError(f"{path} already exists; pass --force to overwrite it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE)
    return path


def config_edit(path: Path | None = None) -> Path:
    """Opens the config file in $EDITOR, creating it from the template first
    if it does not exist yet."""
    import os
    import subprocess

    path = path or CONFIG_PATH
    if not path.exists():
        config_init(path)
    editor = os.environ.get("EDITOR", "vi")
    subprocess.run([editor, str(path)], check=False)
    return path
