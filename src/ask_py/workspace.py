"""The directory `ask` answers about.

Unlike the Go original, there is no index to consult and therefore no notion
of "the nearest indexed directory at or above this one" — the workspace is
always the current working directory. There is no flag to point `ask`
somewhere else; `cd` there first.
"""

from __future__ import annotations

from pathlib import Path


def resolve_root() -> Path:
    """The root every tool call is confined to: the current directory and
    everything under it."""
    return Path.cwd().resolve()
