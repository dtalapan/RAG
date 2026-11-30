*This project has been created as part of the 42 curriculum by dtalapan.*

<h1 align="center">RAG against the Machine</h1>

<p align="center">
A retrieval expanded question answering system over the vLLM codebase.<br/>
Finds the exact source spans that answer a questions, then generates a grounded reply with citations.
</p>

<p align="center">
  <a href="#description">Description</a> •
  <a href="#installation">Installation</a> •
  <a href="#usage">Usage</a> •
  <a href="architecture">Architecture</a> •
  <a href="chunking">Chunking</a> •
  <a href="retrieval">Retrieval</a> •
  <a href="bonuses">Bonuses</a> •
  <a href="performance">Performance</a> •
  <a href="limitations">Limitations</a> •
</p>

---

## Description

A language model knows only what it was trained on. Adding knowledge by re-training is slow and expensive. RAG takes another route: it gives the model access to an external corpus and lets it pull from there at answer time.

This project builds such a system for vLLM. Given a natural language question, it retrives the most relevant character spans from a 1,500 file corpus of Python and Markdown, then hands those spans to Qwen, which for this project' requirements are Qwen 3-0.6B, a 0.6 parameter local model, which produces an answer grounded in them. The pipeline is jduged on wheter it retrieves the right locations and stays faightful to them, measured with recall@5, which is a retrieved span counts as correct when it overlaps a reference span by at least 5%.

Every stage, from chunking, indexing, retrieval, generation and evalution is implemented without external retrieval libraries. Due to that, the only third party dependencies are `pydantic`, `fire`, `tqdm`, `transformers` and `torch`. BM25, RRF fusion and the caching layer are all implamented using standard libraries.

On top of the mandatory, the project contains all the five bonus features: semantic embeddings, hybrid retrieval with cross encoder rerank, incremental indexing, caching and a local HTTP API. Each one are documented and tested in [Bonuses](#Bonuses).


## Installation


### Requirements

Python 3.10 or later and [uv](https://docs.astral.sh/uv) are required. The project runs on CPU only as per requirements. Total disk footprint is around 3 GB, where 38 MB for the vLLM corpus, roughly 100 MB for BM25 index and the optional embeddings and 1.6GB for the two model weight files.

The corpus must live at `data/raw/vllm-0.10.1/` before indexing. Datasets are read from `data/datasets/UnansweredQuestions/` and `data/datasets/AnsweredQuestions/`. Both are given by intra.


### Setting up the environment

```bash
make install
```
This runs `uv sync` and creates `.venv/` from `pyproject.toml` and `uv.lock`. PyTorch is installed from a CPU-only index, the fault wheel is 2GB of CUDA runtime that this project will never use (again, since requirements want).

[Small note: `make install` wraps `uv sync` and adds the cache directory setup described below. Running `uv sync` on its own also works, since the Makefile only exists to make the sgoinfre redirection automatic.]

For those students evaluating this project, our lovely 42 computers give us each student around 4GB of home directory, which is not enough for cache this project generates and needs. Due to that, the `Makefile`, therefore, it redirects both the `uv` package cache and the HuggingFace model cache to `/sgoinfre/$USER/.cache/` whenever that path is writable. On a machine without sgoinfree, the fallback is `./.cache/` inside the project directory. If you want to change the directories for both due to space constraints in case of missing `sgoingfre`, modify the `Makefile` and set the environment variables `UV_CACHE_DIR` and `HF_HOME` to your preferred locations.


### First run

Two things happen only once:
1. `uv run python -m src index` chunks and tokenizes every text file under `data/raw/`, then writes the BM25 index to `data/processed/`. About 20 seconds, producing a 50 MB gzipped JSON file plus a pickle used for fast cold-start.
2. The first call to `search`, `answer` or `/ready` downloads Qwen/Qwen3-0.6B (~1.2 GB) into `$HF_HOME`.

if `index` is run with `--with-embeddings`, MiniLM is downloaded as well (~90 MB) and 33,700 chunk embeddings are computed in roughly five minutes on CPU. These would only be used by the `semantic` and `hybrid` retrieval modes, the default `bm25` mode never reads them.


### Environment variables

Two variables matter and both are already set by the `Makefile` when targets like `make install` and `make run` are used:

- `HF_HOME` - where HuggingFace stores downloaded models

- `UV_CACHE_DIR` - where uv stores the Python package cache

If `uv run python -m src ...` is invoked directly from a shell, without going through the `Makefile`, these fall back to `~/.cache.`. As mentioned before, that still works, it just consumes more space in the home directory.



## Usage

Everything goes through one entry point. The CLI is built with Python Fire,
so each command maps to a method on a single class:

```bash
uv run python -m src <command> [flags]
```

The commands split into two groups. Index management is run once or
again only when the corpus changes. Query commands are run per question,
per dataset or served over HTTP.

### Managing the index

```bash
# Full rebuild, about 20 seconds
uv run python -m src index

# Same, but also compute embeddings for semantic and hybrid modes
uv run python -m src index --with-embeddings

# Re-chunk only the files whose modification time or size has changed
uv run python -m src index --incremental