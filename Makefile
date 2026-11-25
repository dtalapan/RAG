# --- Storage paths for the project, be careful ---
# Override by exporting HF_HOME / UV_CACHE_DIR before running make,
# or by passing them on the command line:  make install HF_HOME=/path
SGOINFRE := /sgoinfre/$(USER)
ifeq ($(shell test -w $(SGOINFRE) && echo ok),ok)
  CACHE_ROOT := $(SGOINFRE)/.cache
else
  CACHE_ROOT := $(CURDIR)/.cache
endif

HF_HOME ?= /sgoinfre/$(USER)/.cache/huggingface
UV_CACHE_DIR ?= $(CURDIR)/.uv-cache

export HF_HOME
export UV_CACHE_DIR

# --- the rest lol ---
.PHONY: install init-dirs run debug clean lint lint-strict test serve index-incremental clean-cache env

init-dirs:
	@mkdir -p "$(HF_HOME)"
	@mkdir -p "$(UV_CACHE_DIR)"

install: init-dirs
	uv sync

run:
	uv run python -m src --help

debug:
	uv run python -m pdb -m src

clean:
	rm -rf .mypy_cache .pytest_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .mypy_cache -prune -exec rm -rf {} +

lint:
	uv run flake8 .
	uv run mypy .

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

env:
	@echo "HF_HOME = $(HF_HOME)"
	@echo "UV_CACHE_DIR = $(UV_CACHE_DIR)"
	@echo "CURDIR = $(CURDIR)"
	@echo "USER = $(USER)"

test:
	uv run pytest -v

serve:
	uv run python -m src serve --host 127.0.0.1 --port 8000

index-incremental:
	uv run python -m src index --incremental

clean-cache:
	rm -f data/processed/cache.db