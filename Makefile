# ask-py — development and packaging tasks.
#
# Everything runs through `uv`, so no virtualenv needs to be activated first:
# each target syncs what it needs into .venv/ and runs from there.

UV      ?= uv
PYTHON  ?= $(UV) run python
APP     := ask
PKG     := ask-py
DIST    := dist
BUILD   := build

# PyInstaller writes ask.exe on Windows, ask everywhere else.
ifeq ($(OS),Windows_NT)
EXE := .exe
else
EXE :=
endif

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

# --- environment -----------------------------------------------------------

.PHONY: sync
sync: ## Install runtime + dev dependencies into .venv
	$(UV) sync

.PHONY: lock
lock: ## Refresh uv.lock from pyproject.toml
	$(UV) lock

# --- develop ---------------------------------------------------------------

.PHONY: run
run: ## Ask a question: make run Q="how does auth work?"
	@test -n "$(Q)" || { echo 'usage: make run Q="your question"' >&2; exit 2; }
	$(UV) run $(APP) $(ARGS) "$(Q)"

.PHONY: test
test: ## Run the test suite
	$(UV) run pytest

.PHONY: lint
lint: ## Check style with ruff (fetched on demand)
	$(UV) tool run ruff check src tests

.PHONY: format
format: ## Reformat with ruff (fetched on demand)
	$(UV) tool run ruff format src tests

# --- build -----------------------------------------------------------------

.PHONY: build
build: ## Build the wheel and sdist into dist/
	$(UV) build

.PHONY: binary
binary: ## Build a standalone executable into dist/
	$(UV) run --with pyinstaller pyinstaller \
		--onefile \
		--name $(APP) \
		--distpath $(DIST) \
		--workpath $(BUILD)/pyinstaller \
		--specpath $(BUILD) \
		--collect-all langchain_ollama \
		--collect-all langchain_core \
		packaging/entrypoint.py
	@echo "built $(DIST)/$(APP)$(EXE)"

.PHONY: install
install: ## Install `ask` on PATH as a uv tool
	$(UV) tool install --force .

.PHONY: uninstall
uninstall: ## Remove the installed `ask` tool
	$(UV) tool uninstall $(PKG)

# --- housekeeping ----------------------------------------------------------

.PHONY: clean
clean: ## Remove build output and caches
	rm -rf $(DIST) $(BUILD) .pytest_cache src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

.PHONY: distclean
distclean: clean ## Also remove the virtualenv
	rm -rf .venv
