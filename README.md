# ask-py

`ask` answers questions about the codebase in your current directory, using
a local, tool-calling LLM agent backed by [Ollama](https://ollama.com). It
reads the live filesystem — there is no indexing step, no embeddings, no
vector database. A question costs a handful of tool calls (list a directory,
grep for a string, read a file) and one final answer, all grounded in what
those calls actually turned up.

This is a small, from-scratch Python reimplementation of an earlier Go tool
of the same shape, stripped of its retrieval-augmented-generation machinery
(no indexing, no embeddings, no hybrid vector/keyword search) in favour of an
agent that just looks at the code directly, and built on
[LangChain](https://python.langchain.com/)'s tool-calling and
[`langchain-ollama`](https://pypi.org/project/langchain-ollama/) rather than
a hand-rolled JSON-schema decision loop.

## Install

Requires [`uv`](https://docs.astral.sh/uv/) and a running
[Ollama](https://ollama.com) with a model that supports **tool calling**
(e.g. `qwen2.5-coder`, `qwen2.5`, `llama3.1`, `mistral-nemo`):

```bash
uv sync
ollama pull qwen2.5-coder:7b
```

## Use

```bash
cd ~/some/project
uv run ask "how does authentication work?"
uv run ask --trace "where is the retry logic?"   # print each tool call as it runs
```

`ask` always answers about the directory you run it in and everything under
it — there is no flag to point it elsewhere; `cd` there first.

## Tools

The agent has five tools, all confined to the current directory and its
subdirectories:

| Tool | Answers |
|------|---------|
| `list_dir(path=".")` | what does this directory hold, one level deep |
| `tree(path=".")` | every file under a directory, recursively |
| `find(name)` | which file paths contain this substring |
| `grep(substring)` | which lines contain this exact text |
| `read_file(path)` | the contents of one file, numbered from the top |

It calls one tool per turn, refuses to repeat an identical call, and stops
as soon as it can name the file and function that answer the question — or
after `agent.max_steps` calls, whichever comes first. Either way it writes an
answer; a budget cut short just means the answer says what remains
uncertain.

## Configuration

Entirely optional — every setting has a default. `ask config init` writes
`~/.ask-py/config.toml` with every field commented; `ask config edit` opens
it in `$EDITOR` (creating it first if it doesn't exist yet):

```bash
uv run ask config init
uv run ask config edit
```

```toml
[ollama]
base_url = "http://localhost:11434"
model = "qwen2.5-coder:7b"   # must support Ollama's tool-calling API
timeout_seconds = 300

[agent]
max_steps = 4          # tool calls one question may cost
max_repairs = 2         # bad tool calls handed back before giving up on one
context_budget = 24000  # characters of gathered text the answer prompt may carry
max_read_lines = 200    # lines one read_file call returns
max_grep_matches = 60   # matching lines one grep call reports
num_ctx = 8192          # context window Ollama loads the model with
temperature = 0.1       # decision turns; the final answer always runs at 0.7

[workspace]
exclude = []            # extra names/patterns, added to the built-in list
                        # (.git, .hg, .svn, .idea, .vscode, .venv, __pycache__,
                        # .gradle, node_modules, vendor, dist, build, target)
```

There are no command-line flags that override these values — change the
config file instead. `--config PATH` points `ask` at a different file to
read; `--trace` prints each tool call as it happens.

## Logs

Every run appends structured JSON Lines to `~/.ask-py/ask.log`: the question
and the effective config, every tool call with its status and timing, every
LLM call's duration and token counts (when Ollama reports them), and how the
run ended. Nothing here is meant for a human to watch live — that's what
`--trace` is for — this is the record to go back to when a run was too slow,
too shallow, or ran out of budget, to see which config knob (`max_steps`,
`num_ctx`, `context_budget`, ...) actually needs adjusting.

## Development

```bash
uv sync
uv run pytest
```

A `Makefile` wraps the same commands (everything runs through `uv`, so no
virtualenv needs activating first). `make` on its own lists the targets:

```bash
make sync                       # install runtime + dev dependencies
make test                       # run the test suite
make run Q="where is retry?"    # ask a question; ARGS="--trace" for tool calls
make lint                       # ruff check, fetched on demand
```

## Build

```bash
make build     # wheel + sdist into dist/
make binary    # standalone executable into dist/ (ask, or ask.exe on Windows)
make install   # install `ask` on PATH as a uv tool (make uninstall removes it)
make clean     # remove dist/, build/ and caches
```

`make build` produces the usual `dist/ask_py-<version>-py3-none-any.whl` and
sdist, installable anywhere with a Python 3.11+ interpreter. `make binary`
freezes the CLI with [PyInstaller](https://pyinstaller.org) into one
self-contained file that needs no Python at all — it wraps
`packaging/entrypoint.py`, which is just the `ask` console script spelled as
a module PyInstaller can freeze. PyInstaller is pulled in for that build only
(`uv run --with pyinstaller`) and is not a project dependency. Either way the
binary still talks to a running Ollama; only Python is bundled, not the
model.
