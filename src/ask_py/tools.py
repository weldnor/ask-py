"""The agent's tools: ls / tree / find / grep / read, all working straight
off the live filesystem.

This is the direct replacement for the Go original's `internal/tools`, minus
`tool_search.go` — there is no index to search, so that tool has no
equivalent here at all. What is left is exactly the filesystem-facing half of
the original tool set, ported behaviour for behaviour (the same length
bounds, the same binary-file sniffing, the same "how many more were left
out" accounting) but reading files directly instead of through
`internal/index.VectorDB`.

Each LangChain `@tool` is built by `build_tools`, a small factory, because a
tool function needs the workspace root and the configured limits baked in
before the model ever sees it — `@tool` itself has no way to take those as
arguments from the model.
"""

from __future__ import annotations

import fnmatch
import os
from collections.abc import Iterator, Sequence
from pathlib import Path

from langchain_core.tools import BaseTool, tool

from .config import AgentConfig

# Bounds shared with the Go original (`tool_ls.go`, `tool_grep.go`,
# `tool_find.go`): short enough that a careless call cannot fill the model's
# context window by itself.
MAX_LIST_ENTRIES = 200
MIN_SUBSTRING_LEN = 2
MAX_SUBSTRING_LEN = 200
MAX_GREP_LINE_LEN = 240
MAX_GREP_FILE_SIZE = 2 * 1024 * 1024


class InvalidToolCall(Exception):
    """An argument the model can fix by trying again — a path outside the
    workspace, a substring too short, a directory that does not exist. The
    agent loop hands the message back instead of failing outright."""


def _excluded(name: str, excludes: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in excludes)


def _iter_files(directory: Path, excludes: Sequence[str]) -> Iterator[Path]:
    """Every file under `directory`, recursively, skipping excluded
    directories (pruned, so their contents are never even visited) and
    excluded file names."""
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames[:] = sorted(d for d in dirnames if not _excluded(d, excludes))
        for name in sorted(filenames):
            if not _excluded(name, excludes):
                yield Path(dirpath) / name


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _resolve(root: Path, raw: str, *, hint: str) -> Path:
    """Turns whatever path the model sent back into an absolute path
    confined to `root`, the way `tool_ls.go`'s `normalizeDir` and
    `tool_read.go`'s `resolve` do."""
    raw = (raw or "").strip()
    candidate = root if raw in ("", ".") else Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise InvalidToolCall(
            f"{raw!r} points outside the workspace; {hint}."
        ) from None
    return resolved


def _check_substring(value: str, *, field: str) -> str:
    value = (value or "").strip()
    if not value:
        raise InvalidToolCall(f'the {field} needs a non-empty argument.')
    if len(value) < MIN_SUBSTRING_LEN:
        raise InvalidToolCall(
            f"{value!r} is too short; use at least {MIN_SUBSTRING_LEN} characters."
        )
    if len(value) > MAX_SUBSTRING_LEN:
        raise InvalidToolCall(
            f"{field} is {len(value)} characters long; keep it under "
            f"{MAX_SUBSTRING_LEN} and look for one thing at a time."
        )
    return value


def _grep_file(path: Path, needle: str) -> list[tuple[int, str]]:
    """The matching lines of one file, or none of it looks like text, is too
    big, or cannot be read — a stale or oversized file is skipped, not an
    error, exactly like `grepFile` in the Go original."""
    try:
        if path.stat().st_size > MAX_GREP_FILE_SIZE:
            return []
        data = path.read_bytes()
    except OSError:
        return []
    if b"\x00" in data[:4096]:
        return []

    text = data.decode("utf-8", errors="replace")
    out = []
    for number, line in enumerate(text.splitlines(), start=1):
        if needle in line.lower():
            out.append((number, _trim_line(line)))
    return out


def _trim_line(line: str) -> str:
    line = line.rstrip()
    if len(line) > MAX_GREP_LINE_LEN:
        line = line[:MAX_GREP_LINE_LEN] + " …"
    return line


def build_tools(root: Path, agent_cfg: AgentConfig, excludes: Sequence[str]) -> list[BaseTool]:
    """Builds the five tools, closed over this run's workspace root, exclude
    patterns and size limits."""
    max_read_lines = agent_cfg.max_read_lines
    max_grep_matches = agent_cfg.max_grep_matches
    excludes = tuple(excludes)

    @tool(parse_docstring=True)
    def list_dir(path: str = ".") -> str:
        """List the immediate files and subdirectories of a directory.

        Args:
            path: Directory relative to the workspace root; "." is the workspace itself.
        """
        directory = _resolve(root, path, hint="list a directory inside it")
        if not directory.is_dir():
            raise InvalidToolCall(f"{path!r} is not a directory.")
        label = _rel(root, directory) or "."

        dirs, files = [], []
        with os.scandir(directory) as entries:
            for entry in entries:
                if _excluded(entry.name, excludes):
                    continue
                (dirs if entry.is_dir() else files).append(entry.name)
        dirs.sort()
        files.sort()

        lines = [f"{label} holds {len(files)} files and {len(dirs)} subdirectories:"]
        shown = 0
        for name in (*dirs, *files):
            if shown >= MAX_LIST_ENTRIES:
                break
            lines.append(f"{name}/" if name in dirs else name)
            shown += 1
        rest = len(dirs) + len(files) - shown
        if rest > 0:
            lines.append(f"… and {rest} more.")
        lines.append("Read one of these files, or list a subdirectory, to see more.")
        return "\n".join(lines)

    @tool(parse_docstring=True)
    def tree(path: str = ".") -> str:
        """List every file under a directory, recursively.

        Args:
            path: Directory relative to the workspace root; "." is the workspace itself.
        """
        directory = _resolve(root, path, hint="list a directory inside it")
        if not directory.is_dir():
            raise InvalidToolCall(f"{path!r} is not a directory.")
        label = _rel(root, directory) or "."

        files = sorted(_rel(root, p) for p in _iter_files(directory, excludes))
        if not files:
            raise InvalidToolCall(f"{label} holds no files; list {'.'!r} first to see what the workspace holds.")

        lines = [f"{label} holds {len(files)} files, recursively:"]
        shown = files[:MAX_LIST_ENTRIES]
        lines.extend(shown)
        if len(files) > len(shown):
            lines.append(f"… and {len(files) - len(shown)} more.")
        lines.append("Read one of these files to see its source.")
        return "\n".join(lines)

    @tool(parse_docstring=True)
    def find(name: str) -> str:
        """Find files under the workspace whose path contains a substring.

        Args:
            name: Substring to look for in a file path, e.g. a filename or part of one.
        """
        name = _check_substring(name, field="name")
        needle = name.lower()
        matched = sorted(
            rel for p in _iter_files(root, excludes)
            if needle in (rel := _rel(root, p)).lower()
        )
        if not matched:
            return (
                f"find {name!r} matched no file path. The name may be spelled "
                f"differently; try tree to see what a directory holds."
            )

        shown = matched[:MAX_LIST_ENTRIES]
        plural = "" if len(matched) == 1 else "s"
        lines = [f"find {name!r} matched {len(matched)} file{plural}:", *shown]
        if len(matched) > len(shown):
            lines.append(f"… and {len(matched) - len(shown)} more.")
        lines.append("Read one of these files to see its source.")
        return "\n".join(lines)

    @tool(parse_docstring=True)
    def grep(substring: str) -> str:
        """Find a literal string in the workspace files and get back the matching lines.

        Args:
            substring: Exact text to look for; not a regular expression.
        """
        substring = _check_substring(substring, field="substring")
        needle = substring.lower()

        total = 0
        shown = 0
        blocks: list[str] = []
        for p in _iter_files(root, excludes):
            matches = _grep_file(p, needle)
            if not matches:
                continue
            total += len(matches)
            if shown >= max_grep_matches:
                continue
            take = matches[: max_grep_matches - shown]
            shown += len(take)
            rel = _rel(root, p)
            blocks.extend(f"{rel}:{number}: {text}" for number, text in take)

        if total == 0:
            return (
                f"grep {substring!r} found nothing. The text may be spelled "
                f"differently; try other words or search for the idea instead."
            )

        header = f"grep {substring!r} found {total} matching lines"
        if shown < total:
            header += f", of which the first {shown} are listed"
        lines = [header + ":", *blocks]
        if shown < total:
            lines.append("Narrow the substring if the file you want is not listed.")
        lines.append("Read one of these files to see what surrounds a match.")
        return "\n".join(lines)

    @tool(parse_docstring=True)
    def read_file(path: str) -> str:
        """Read a file from the top, numbering each line.

        Args:
            path: Path relative to the workspace root, as shown by list_dir/tree/find.
        """
        target = _resolve(root, path, hint="use a path as shown by list_dir/tree/find")
        if not target.exists():
            raise InvalidToolCall(
                f"{path!r} does not exist; use a path as shown by list_dir/tree/find."
            )
        if target.is_dir():
            raise InvalidToolCall(f"{path!r} is a directory; use list_dir or tree to see what it holds.")

        try:
            data = target.read_bytes()
        except OSError as e:
            raise InvalidToolCall(f"{path!r} could not be read: {e}") from None
        if b"\x00" in data[:4096]:
            raise InvalidToolCall(f"{path!r} looks like a binary file; it cannot be shown as text.")

        all_lines = data.decode("utf-8", errors="replace").splitlines()
        if not all_lines:
            raise InvalidToolCall(f"{path!r} is empty.")
        total = len(all_lines)
        lines = all_lines[:max_read_lines]

        rel = _rel(root, target)
        body = "\n".join(f"{i:5d} | {line}" for i, line in enumerate(lines, start=1))
        result = f"{rel} lines 1-{len(lines)}:\n{body}"
        if total > len(lines):
            result += (
                f"\n… {total - len(lines)} more lines not shown; grep for text "
                f"further in the file if you need it."
            )
        return result

    return [list_dir, tree, find, grep, read_file]
