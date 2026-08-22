"""The `ask` command line: `ask "question"`, plus `ask config init`/`ask
config edit`.

`config` is the only subcommand — asking a question is not spelled as one,
so `ask "question"` keeps working without a leading verb. `main()`
special-cases a first argument of "config" and otherwise treats the
argument list as the question command's.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

from . import config as config_mod
from .agent import answer as run_agent
from .llm import OllamaUnavailable, check_health
from .logging_setup import RunLogger
from .workspace import resolve_root


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "config":
        return _config_main(argv[1:])
    return _ask_main(argv)


def _ask_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="ask",
        description="Ask a question about the codebase in the current directory.",
    )
    parser.add_argument("question", help="the question to ask")
    parser.add_argument("--trace", action="store_true", help="print each tool call as it runs")
    parser.add_argument(
        "--config", metavar="PATH",
        help="read config from PATH instead of ~/.ask-py/config.toml",
    )
    args = parser.parse_args(argv)

    cfg = config_mod.load_config(Path(args.config) if args.config else None)
    root = resolve_root()

    try:
        check_health(cfg.ollama)
    except OllamaUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    logger = RunLogger()
    logger.run_start(question=args.question, root=str(root), config=dataclasses.asdict(cfg))

    result = run_agent(args.question, root, cfg, trace=args.trace, run_logger=logger)

    print()
    print(result.answer)
    if result.truncated:
        note = "ran out of tool calls" if result.stop.value == "budget" else "search was cut short"
        print(f"\n({note}; the answer above may be incomplete)")
    return 0


def _config_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="ask config")
    sub = parser.add_subparsers(dest="action", required=True)

    init_parser = sub.add_parser("init", help="write the default config file")
    init_parser.add_argument("--force", action="store_true", help="overwrite an existing config file")

    sub.add_parser("edit", help="open the config file in $EDITOR")

    args = parser.parse_args(argv)

    if args.action == "init":
        try:
            path = config_mod.config_init(force=args.force)
        except FileExistsError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"wrote {path}")
        return 0

    path = config_mod.config_edit()
    print(f"edited {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
