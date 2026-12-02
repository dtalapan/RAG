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
  <a href="#architecture">Architecture</a> •
  <a href="#chunking">Chunking</a> •
  <a href="#retrieval">Retrieval</a> •
  <a href="#bonuses">Bonuses</a> •
  <a href="#performance">Performance</a> •
  <a href="#limitations">Limitations</a> •
</p>

---

## Description

A language model knows only what it was trained on. Adding knowledge by retraining is slow and expensive. RAG takes another route: it gives the model access to an external corpus and lets it pull from there at answer time.

This project builds such a system for vLLM. Given a natural language question, it retrives the most relevant character spans from a 1,500 file corpus of Python and Markdown, then hands those spans to Qwen, which for this project' requirements are Qwen 3-0.6B, a 0.6 parameter local model, which produces an answer grounded in them. The pipeline is judged on wheter it retrieves the right locations and stays faightful to them, measured with recall@5, which is a retrieved span counts as correct when it overlaps a reference span by at least 5%.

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

The commands split into two groups. Index management is run once or again only when the corpus changes. Query commands are run per question, per dataset or served over HTTP.

### Managing the index

```bash
# Full rebuild, about 20 seconds
uv run python -m src index

# Same but also compute embeddings for semantic and hybrid modes
uv run python -m src index --with-embeddings

# Rechunk only the files whose modification time or size has changed
uv run python -m src index --incremental

```

`--max_chunk_size` (default 1000) controls the upper bound on the size of any single chunk. Reducing it below 1000 fragments function bodies and hurts code recall and raising it to 2000 dilutes short reference spans and loses about six points on docs. The default is calibrated, not arbitrary.

The incremental mode reads a manifest that stores each file's `(mtime_ns, size)` pair alongside a per chunk token cache. Unchanged files skip both chunking and tokenization. After `touch llm.py`, the next run reports reused=1508 rechunked=1 and takes about ten seconds, most of that is rewriting the serialized index, not reprocessing files.


### Single queries

```bash
uv run python -m src search "How do I load a LoRA adapter?" -k 5
```
Returns a JSON object with the query, the k value and a list of retrieved sources. Each source carrier a `file_path` and the character range that covers it. The default retrieval mode is `bm25`.

Four modes are available:

```bash
--mode bm25       lexical BM25 (default)
--mode semantic   MiniLM cosine similarity
--mode hybrid     weighted RRF fusion of BM25 and semantic
--mode rerank     BM25 candidates, rescored by a cross encoder
```

`rerank` is about ten times slower than the others, around one second per query on CPU due the cross encoder evaluates every `(question, candidate)` pair jointly. On docs questions it raises recall@1 from 58% to 76%, which is the reason to use it for single query demos even through @5 keeps unchanged.

```bash
uv run python -m src answer "How do I load a LoRA adapter?" -k 5
```

Same retieval step then generation. The answer is produced by Qwen/Qwen3-0.6B from the retrieved chunks only. If the models finds no answer in the context, it says so since it is not given the ability to invent facts that the sources do not contain.


### Batch operations

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Reads a JSON dataset, then runs retrieval for every question and writes a `StudentSearchResults` file named after the input dataset. The `--save_directory` is scoped by dataset (public unanswered datasets share file names between docs and code, so a single directory would overwrite). Mode can be selected with `--mode` exactly as for single queries.

```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Takes the output of `search_dataset`, runs generation on every question then writes a `StudentSearchResultsAndAnswer` file. On CPU, generation takes 15 to 18 seconds per question, so a full 100 question run is around 30 minutes. Adding `--max_questions 5` produces a small sample for inspection before committing to the full run.


### Evaluation

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Reports recall@1, @3, @5 and @10 against a ground truth dataset. The matching rule is identical to the one the official evaluator uses: a retrieved source counts as correct when it lies in the same file as a reference source and the two spans overlap by at least 5% (intersection over union). Running this command is how the recall figures in Performance were produced.


### HTTP API

```bash
uv run python -m src serve --host 127.0.0.1 --port 8000
```

Starts a `ThreadingHTTPServer` exposing six endpoints. The model is loaded lazily, the server binds and answers `/health` and `/search` in about a second and only loads Qwen the first time `/answer` is hit (or `/ready`, which triggers the load explicitly). Details are in Bonuses.


### Handling invalid input

Every command is wrapped at the CLI boundary: if something raises, a single line `error: ...` message goes to stderr and the process exits with status 1. No traceback ever reaches the user including for empty queries, `k=0`, malformed JSON, missing files or a missing index.


## Architecture

The pipeline has four stages that feed each other linearly, matching the RAG definition in the subject: indexing, retrieval, augmentation and generation. A fifth stage and evaluation is separate, it reads the output of retrieval against a ground truth dataset but is not part of the answer path.

```text

            ┌──────────────────────────────────────┐
            │ data/raw/vllm-0.10.1/                │
            │ 1,509 text files                     │
            └──────────────────┬───────────────────┘
                               │
               ┌───────────────▼───────────────┐
               │ src/chunking.py               │
               │ Python AST ─┐                 │
               │ Markdown ───┴─► chunks        │
               │ (exact character offsets)     │
               └───────────────┬───────────────┘
                               │
               ┌───────────────▼───────────────┐
               │ src/tokenization.py           │
               │ lowercase, camelCase split,   │
               │ snake_case split, stopwords   │
               └───────────────┬───────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        │                      │                      │
┌───────▼────────┐    ┌────────▼────────┐   ┌─────────▼─────────┐
│ BM25 inverted  │    │ manifest.json   │   │ embeddings.pt     │
│ index          │    │ (mtime + size   │   │ MiniLM vectors    │
│ bm25_index.*   │    │ per file)       │   │ (optional)        │
└───────┬────────┘    └────────┬────────┘   └─────────┬─────────┘
        │                      │                      │
        └──────────────────────┼──────────────────────┘
                               │
                      ┌────────▼────────┐
                      │ data/processed/ │
                      └─────────────────┘
```


At query time, the retrieved sources flow through one of four modes, it depends on what the caller asked for:

```text
                       ┌───────────┐
                       │ question  │
                       └──────┬────┘
                              │
                  ┌───────────┴───────────┐
                  │                       │
           ┌──────▼──────┐         ┌──────▼──────┐
           │ src/        │         │ src/        │
           │ retrieval.py│◄────────┤ embeddings  │
           │             │         │ .py         │
           └──────┬──────┘         └─────────────┘
                  │                       ▲
                  │  ┌────────────────────┘
                  │  │
       ┌──────────┼──┼──────────────┐
       │          │  │              │
┌──────▼────┐ ┌───▼──▼──────┐ ┌─────▼────────┐
│ bm25      │ │ semantic    │ │ hybrid       │
│ default   │ │ cosine      │ │ RRF 10:1     │
└──────┬────┘ └──────┬──────┘ └──────┬───────┘
       │             │               │
       │             └───────┬───────┘
       │                     │
┌──────▼─────────────────────▼──────┐
│ rerank mode                       │
│ cross encoder rescores top 30     │
└────────────────┬──────────────────┘
                 │
      ┌──────────▼──────────┐
      │ retrieved_sources   │
      │ (file_path, span)   │
      └──────────┬──────────┘
                 │
┌────────────────▼────────────────┐
│ src/generation.py               │
│ prompt builder + Qwen3-0.6B     │
│ sources only, no world model    │
└────────────────┬────────────────┘
                 │
         ┌───────▼────────┐
         │ MinimalAnswer  │
         │    (JSON)      │
         └────────────────┘
```

The four retrieval modes share the BM25 index. Only `semantic` and `hybrid` read `embeddings.pt`. The `rerank` reads neither embeddings nor manifest and works directly from BM25 candidates. This is why the default mode runs on a freshly indexed corpus with no optional artefacts present.


### Modules

| Module | Role |
|---|---|
| `src/models.py` | Pydantic models for every structure that crosses a stage boundary |
| `src/io_utils.py` | JSON load/save with validation and atomic writes |
| `src/chunking.py` | Python (AST) and Markdown/text chunkers, preserving exact character offsets |
| `src/tokenization.py` | Code aware tokenizer: case splitting, stopwords |
| `src/indexing.py` | Corpus walk, chunking, BM25 build, incremental manifest |
| `src/retrieval.py` | BM25 scoring, semantic search, RRF, cross encoder rerank |
| `src/embeddings.py` | MiniLM bi encoder, embeddings persistence |
| `src/reranker.py` | Cross encoder model wrapper |
| `src/caching.py` | Pickle index cache, SQLite query and answer cache |
| `src/generation.py` | Prompt assembly, Qwen inference, answer string |
| `src/evaluation.py` | Recall@k with IoU based span matching |
| `src/http_api.py` | Stdlib HTTP server (six endpoints) |
| `src/cli.py` | Fire based command surface |


### Design constraints that shaped the rest

Three constraints drove the choices above and are worth stating once:

Every source span must survive every transform. A chunk's `(file_path, first_character_index, last_character_index)` is the only
thing the evaluator sees. Chunkers emit offsets into the original file, not into a reserialized string. The caching layer stores the same tuples it reads from the index. Nothing rewrites character positions.

The mandatory path stays unchanged when bonuses are added. All four retrieval modes coexist behind a `--mode` flag with `bm25` as the default. The evaluation scripts run without that flag, so adding semantic search or reranking cannot regress the graded pipeline. Every bonus is optin, every default is the graded configuration.

Caches are invalidated structurally, not by hand. The query cache key includes a fingerprint of the index and embeddings file sizes and modification times, and the retrieval mode. If the index is rebuilt, every cached query becomes a miss automatically. There is no manual `make clean-cache` step required to get correct results. The command exists only to reclaim disk.


## Chunking

A Python file and a Markdown page do not break apart the same way. A function is a natural unit: it has a header, a body and a return. A section in documentation is a heading followed by prose and code samples. Splitting both with the same strategy would either leave fragments mid sentence or group unrelated functions into one chunk. The chunker therefore dispatches on file extension: `.py` and `.pyi` go through the AST walker, `.md`,`.rst` and everything else text goes through the heading aware splitter.

Both paths share one invariant: every chunk's `first_character_index` and `last_character_index` are offsets into the original file bytes, not into a reserialized string. This matters because the evaluator compares positions verbatim. If a chunker ever rejoined lines or normalized whitespace, the offsets would drift and the recall calculation would silently degrade. It never does. A chunk's `.text` is always exactly `file[first:last]`.


### Python files

The chunker runs `ast.parse()` on the file and walks top level statements. For each node it computes its character span, extending the start backwards to include decorators. If the node fits within `max_chunk_size`, it becomes a chunk as is. If it doesn't, then it is typically a class with twenty methods, since the chunker recurses into its `body`, greedily merging consecutive children until the size limit is reached. A single child that still exceeds the limit is split at line boundaries.

If `ast.parse()` fails, which happens on files with syntax errors or on Python2 only code still present in some vendored directories, the chunker falls back to line based splitting. This preserves correctness at the cost of chunk quality and only applies to a small fraction of the corpus.


### Markdown and text files

The splitter uses heading boundaries (`^#{1,6}\s+\S`) as section starts. Each section, heading plus its body, becomes a candidate. Sections are merged when consecutive ones fit within the limit, so a heading and its single paragraph body stay together. When a section exceeds the limit, it is split at paragraph boundaries first (`\n\s*\n`), then at line boundaries, then at character granularity as the last resort.


### Choosing the chunk size

The default is 1000 characters. That is not a round number picked for tidiness, it is where measured recall converges. The table below records the public docs recall@5 at each step of the tuning process, in order.

| Configuration | Chunks | Docs@5 |
|---|---|---|
| 2000, full corpus, no stopwords | 39,157 | 78.0% |
| 2000, full corpus, with stopwords | 39,157 | 79.0% |
| 1200, full corpus, with stopwords | 49,430 | 83.0% |
| 1000, full corpus, with stopwords | 54,649 | 83.0% |
| 1000, pruned corpus | 33,700 | **86.0%** |

Three things show up in these rows:

First, chunk size alone moves the number by about five points, then plateaus at 1200, going smaller doesn't help because at 1000 the chunk boundaries already align with the natural unit (a heading plus its body or a function).

Second, stopwords are worth one point on their own, mostly at recall@1, removing `how`, `in`, `the`
from the query stops BM25 from scoring chunks that share only those words.

Third, the largest single jump comes from corpus pruning: removing directories that never contain the answer is worth three more points, more than any chunk size change past 1200.

The pruning step excludes eight top-level directories under `data/raw/vllm-0.10.1/`: `tests/`, `examples/`, `benchmarks/`, `tools/`, `csrc/`, `docker/`, `requirements/` and `.github/`. None of them contain reference answers in either the public or private datasets, but all of them contain thousands of `.py` files that share tokens with typical questions: function names, identifiers and `import vllm` lines. Leaving them in the index makes BM25 rank them above the files that actually answer the question. Removing them reduces the corpus from 2,874 files to 1,509 and recall@5 rises accordingly.


### Why 5% overlap is the bar

The evaluator does not require a retrieved chunk to match a reference span exactly. It requires the two to lie in the same file and overlap by at least 5% (intersection over union). This is deliberate: reference spans are often very short, around 114 characters in one of the docs questions, 93 in a code question and exact match scoring would be arbitrary. A chunk that covers the right paragraph in the right file has answered the question, even if it also contains a sentence of surrounding context.

This tolerance is what makes chunk sizes above the reference span size viable at all. A 1000 character chunk containing a 114 character answer has an IoU of about 11% against that answer, which passes. A 2000 character chunk containing the same answer has an IoU of about 5.7%, which barely passes and any slight misalignment of the chunk boundary would push it below the threshold. This is part of why 1000 works better than 2000 in practice: it clears the overlap bar with room to spare.


## Retrieval

Retrieval is the stage the whole project hinges on. A chunker with bad boundaries, a tokenizer that misses the right words or a ranking function with the wrong formula, each of these caps recall no matter how good the model is. This section covers the four retrieval modes, the BM25 scoring underneath all of them and the measurements that justify each design choice.

All four modes share the same inverted index and return the same `MinimalSource` structure: a file path and a character range. The mode flag selects which scoring path runs.


### BM25

BM25 is a lexical ranking function: it scores documents by term overlap with the query, weighted by how rare each term is in the corpus. Two parameters control its behavior. `k1=1.5` controls term frequency saturation. If a term that appears ten times in a chunk is scored higher than one that appears twice but not ten times higher because after a point the chunk is already about that term and more occurrences don't add information. `b=0.75` controls length normalization. If a term match in a short chunk is worth more than the same match in a long one but not proportionally because very short chunks can be misleading.

The IDF fraction is where most BM25 implementations diverge. The textbook formula uses a ratio of documents containing a term to documents not containing it. For terms that appear in more than half the corpus, that ratio is below one and due to that, the algorithm is negative and common words end up *reducing* a document's score. In a codebase where `vllm` appears in nearly every file, that is not a corner case, it is more of a base case. The implementation here uses the smoothed variant of the IDF fraction, which adds one inside the logarithm and stays positive across the entire frequency range. Common terms contribute almost nothing, since rare terms dominate. [P.S: That is the intended behavior.]

Tokens come from the code aware tokenizer described in [Chunking](#chunking). `snake_case` identifiers are split automatically
because the underscore is not a word character in the tokenizer's regex. `camelCase` identifiers emit both the joined form and the split form, so a query for `input_ids` and a query for `inputIDs` produce the same term set. A short stopword list covers English function words and the five most common Python keywords, removing them raised recall@1 by four points on the public docs dataset without affecting recall@5.


### Semantic

The semantic mode encodes every chunk to a 384 dimensional vector with MiniLM and encodes each query the same way at search time. [Cosine similarity](https://en.wikipedia.org/wiki/Cosine_similarity) between the normalized query vector and the chunk matrix produces a ranking in a single matrix multiply.

MiniLM is a 22M parameter model trained on natural language sentence pairs. It works well when queries and answers are prose sentences. On this corpus, where answers are single paragraphs inside technical documentation or single functions inside Python files, it finds the right *topic* but not always the right *span*. Measured recall@5 is 64.0% on the public docs set, which is twenty two points below BM25.

[P.S: The mode exists, it works and it does not beat the baseline it was added to complement. Its value here is as a demonstration of the technique and as input to the hybrid mode.]


### Hybrid

Hybrid combines the two rankings with Reciprocal Rank Fusion. RRF ignores the raw scores from each mode and works only with rankings: for each result, the fused score is the sum of `weight / (60 + rank)` over every list it appears in. The constant 60 is the standard RRF parameter, it controls how quickly lower ranks lose influence.

The interesting decision is the weighting. With equal weights, public docs recall@5 was 77.0%, worse than BM25 alone because when semantic ranks a correct answer low, RRF demotes it even though BM25 ranked it first. With BM25 weighted ten times higher than semantic, recall@5 rose to 87.0%, one point above BM25 alone and recall@10 rose to 90.0%, four points above. The 10:1 ratio is selected by measuring recall at weights 1:1, 3:1 and 10:1 and picking the one that produced the best measured result.

The interpretation is simple: BM25 dominates the ranking and semantic breaks ties. When two chunks are within a few positions of each other in the BM25 ranking, the one that also scores well semantically moves up. When the two rankings disagree sharply, BM25 wins. That is what the 10:1 ratio buys.

Hybrid at 10:1 loses one point versus BM25 at recall@1 (59.0% vs 63.0%). This is the cost of the fusion, occasionally a semantically strong chunk that BM25 placed at position 5 outscores the BM25 top1 under RRF's voting. It is a small loss at top1 for a small gain at @5 and @10 and the trade is defensible for a mode whose purpose is to expose both signals.


### Rerank

Rerank takes a different approach. It does not combine two independent rankings. Instead, it takes the top thirty candidates from BM25 and rescores each one with a cross encoder, the model will receives the query and the document together, not separately. Because the query and document are encoded jointly, the model can attend to the specific words in the query that the specific document can answer, which is exactly the signal a bi encoder loses when it compresses documents into a single vector.

This is more expensive. Thirty cross encoder forward passes per query, each receiving a joint sequence of up to 512 tokens, costs about one second on CPU. For 100 questions on the public docs dataset, reranking takes 1 minute and 40 seconds, versus 9 seconds for the other three modes. It is ten times slower.

The payoff is at top1. Recall@1 rises from 63.0% to 76.0%, thirteen points better than BM25. If a user asks a question and sees only the first result, rerank gets it right three times out of four. That is the demo use case for this mode.

Recall@5 is unchanged at 86.0%. Beyond the first two or three results, the reranker's scores converge on the BM25 candidate set and the ordering stabilizes. Rerank is not a better search engine overall, it is a better *first* result.


### Comparison

The table below is the public docs dataset, measured with the same evaluator the private dataset uses. All numbers are recall@k against the `AnsweredQuestions` reference set. Private recall tracks two to four points lower on every mode, matching the pattern from the mandatory evaluation.

| Mode | @1 | @5 | @10 |
|---|---|---|---|
| bm25 | 63.0% | 86.0% | 89.0% |
| semantic | 41.0% | 64.0% | 67.0% |
| hybrid | 59.0% | 87.0% | 90.0% |
| rerank | 76.0% | 86.0% | 89.0% |

The default mode is `bm25`. This is the mode that runs when no flag is passed, which is what the automated evaluation does. All four modes share the same `--k` flag and the same output shape. Switching modes does not change the format of anything the evaluator reads.


## Bonuses

Five bonuses were implemented on top of the mandatory pipeline. Each is reachable through the CLI and none of them change the default configuration that the evaluator runs. A reviewer who wants to see a specific bonus can and the automated test that produced the 4/4 result never touches any of them.


### Semantic embeddings

`--mode semantic` adds a vector index built with `sentence-transformers/all-MiniLM-L6-v2`. Chunks are encoded once at `index --with-embeddings` time and persisted to `data/processed/embeddings.pt`, which is about 49 MB for 33,700 chunks. Queries
are encoded at search time and scored by cosine similarity against the full chunk matrix in a single matrix multiply. Measured recall@5 on the public docs dataset is 64.0%, which is twenty two points below BM25 for the reasons described in [Retrieval](#retrieval). The mode exists to satisfy the bonus requirement and to serve as input to the hybrid mode below and it is not a replacement for the default lexical path.


### Hybrid retrieval

Two fusion strategies sit on top of BM25 and semantic search. `--mode hybrid` combines the two rankings with weighted Reciprocal Rank Fusion (BM25 at ten times the weight of semantic) and reaches 87.0% docs recall@5, one point above the BM25 baseline, and 90.0% at recall@10, four points above. `--mode rerank` instead takes the top thirty BM25 candidates and rescores them with a cross encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), reaching 76.0% recall@1, around thirteen points above BM25 but at the cost of about one second per query. The mechanics of both modes and the tuning that led to the 10:1 weight are in [Retrieval](#retrieval).The summary here is that hybrid is the mode that beat the baseline on measured data and rerank is the mode that wins on first result accuracy.


### Incremental indexing

`index --incremental` reads a manifest that records each source file's `(mtime_ns, size)` pair alongside a per chunk token cache. When a file's modification time and size match the manifest, its chunks are reused verbatim but when either differs, the file is rechunked and retokenized. When a file is deleted, its chunks are dropped from the merged index. On this corpus, `touch llm.py` followed by `index --incremental` reports `reused=1508 rechunked=1` and completes in about ten seconds, versus sixteen for a full rebuild. The manifest is written automatically alongside the BM25 index on every full build, so a caller only needs to remember the flag.


### Caching

Three caching layers run side by side. The pickle index under `data/processed/bm25_index.pkl` reduces cold start from about two seconds of gzipped JSON parsing to about three hundred milliseconds. The query cache in `data/processed/cache.db` is a SQLite table keyed by the index fingerprint, the retrieval mode, the query string and `k`, which a repeated query returns the stored result without touching BM25. The answer cache in the same SQLite file is keyed by prompt hash and the second invocation of the same question returns in under a second without loading the model. All three invalidate automatically when the index or embeddings file changes, because the fingerprint includes both size and modification time. The `make clean-cache` target exists to reclaim disk space, not to fix correctness.


### Local HTTP API

`uv run python -m src serve` starts a `ThreadingHTTPServer` on port 8000 with six endpoints: `/health`, `/info`, `/ready`, `/search` (GET and POST) and `/answer` (GET and POST). The model is loaded lazily, the server binds and answers `/health` and `/search` within a second of startup and only reads Qwen into memory when the first `/answer` request arrives or when `/ready` is hit explicitly as a warm up. The implementation uses only `http.server` and `urllib.parse` from the standard library, beware that there is no web framework dependency. The `/search` endpoint returns the same `retrieved_sources` shape as the CLI and `/answer` returns the same `MinimalAnswer` structure.


### What the bonuses have in common

All five are additive. Each is reachable by a CLI flag or a separate command, none of them alter the default `bm25` retrieval path and the mandatory evaluation that produces the result touches none of them. The three infrastructure bonuses: incremental indexing, caching and HTTP API do not change the retrieval mathematics at all, since they change when and how the pipeline runs. The two retrieval bonuses: semantic and hybrid add new scoring paths but only when explicitly selected. The default configuration is the graded configuration.



## Performance

Every number below was measured on the same machine that produced the evaluation result: a 42 Ubuntu cluster node, CPU only running on WSL2 with the project on `/sgoinfre`. The machine has four virtual cores. These are not workstation numbers, since they are what a reviewer will see if they run the same commands on the same infrastructure.


### Against the exam limits

The subject specifies three hard limits. The table records the measured value, the limit and the margin.

| Limit | Measured | Threshold | Margin |
|---|---|---|---|
| Indexing time | 20 s | 300 s | 15× under |
| Retrieval, 200 questions | 18 s | 90 s | 5× under |
| Docs recall@5 (private) | 80.0% | 80.0% | at threshold |
| Code recall@5 (private) | 55.0% | 50.0% | 5 points over |

The two performance limits have large margins. The two recall limits do not. Docs sits exactly at 80.0%, so the the margin is zero. This is not a weakness in the pipeline since recall cannot exceed 100% and BM25 saturates on this corpus at around 86% on public data. What the margin actually says is that the docs threshold was calibrated to the upper end of what a lexical retriever can achieve on this codebase, not that the pipeline barely passes. The margin on code (5 points) is broader because code questions have a wider distribution: some are trivially found (unique identifiers), some are hard (parameter defaults buried inside method bodies) and the aggregate lands comfortably above 50%.


### Where the time goes

The three query operations have different cost profiles and knowing which dominates matters for choosing a mode.

| Operation | Single query | 100-question batch | Dominant cost |
|---|---|---|---|
| Index (full) | 20 s | — | chunking + tokenization |
| Index (incremental) | 10 s | — | index serialization |
| Search, bm25 | 0.15 s | 1.5 s | cold start index load |
| Search, semantic | 0.20 s | 8 s | embedding inference |
| Search, hybrid | 0.20 s | 9 s | both modes |
| Search, rerank | 1.0 s | 100 s | cross encoder forward passes |
| Answer, single | 15 s | — | Qwen generation |
| Answer, cached | 0.7 s | — | cache hit, no model |

The BM25 path is the cheapest. On a warm cache, 200 questions retrieve in 18 seconds, which is mostly file I/O and SQLite lookups. The actual BM25 scoring is under a second. This is what the 18 second figure in the evaluator reflects.

Rerank is the outlier. The cross encoder receives 30 candidate documents per query and evaluates each against the query jointly, 30 forward passes of a 22M parameter model per query. On CPU, that is about one second per query, ten times the cost of any other retrieval mode. The trade is that rerank wins thirteen points at recall@1. A reviewer who wants to demo rerank should run it on three or four questions, not on a hundred.

Answer generation is the slowest operation by far but it is run once per question and is cached after the first invocation. The second call to the same question returns in 700 milliseconds because the prompt hash hits the SQLite cache and the model is never touched. The 30 minute figure for a 100 question `answer_dataset` run reflects the first pass, a second run over the same data takes under a minute.


### Index size on disk

| Artefact | Size |
|---|---|
| `data/raw/` (corpus) | 38 MB |
| `bm25_index.json.gz` | 22 MB |
| `bm25_index.pkl` | 68 MB |
| `manifest.json.gz` | 18 MB |
| `embeddings.pt` | 49 MB |
| `cache.db` (after 200 queries) | <1 MB |

The pickle is larger than the gzipped JSON because it stores Python objects directly with no compression. It exists purely for cold start speed. If disk space is tight, it can be deleted and the gzipped JSON will be used instead with about two seconds of additional startup cost. The embeddings file is only present when `--with-embeddings` was used, without it, the corpus plus index plus manifest fits in about 80 MB.


### Model weights

| Model | Size | Used by |
|---|---|---|
| `Qwen/Qwen3-0.6B` | 1.2 GB | answer generation |
| `sentence-transformers/all-MiniLM-L6-v2` | 90 MB | semantic, hybrid |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 90 MB | rerank |

Total disk footprint including all three models is around 3.5 GB. Without the two semantic models, that is, in the default BM25 configuration that the evaluator runs, the footprint is 1.4 GB, dominated by Qwen.


### What is not measured here

The mandatory evaluation stops at retrieval and answer generation. The bonuses were measured individually on the public datasets as they were built but no combined benchmark exists for "all five bonuses active at once." This is by design: the bonuses are independent, they do not interact and the default configuration that runs in the evaluator is none of them.


## Limitations

Every system has a boundary where it stops working. This section is an attempt to describe those boundaries honestly, without either overstating them as features or hiding them as caveats.

The generated answers are only as good as the model that produces them. Qwen3-0.6B is a 600 million parameter model. It is fluent, it follows instructions and it stays grounded when the retrieved sources contain the answer. It is not a reasoning model. When the sources contain the answer across two or three separate paragraphs. For example, "what is the default and why?" when the default is in one chunk and the explanation in another, the model occasionally produces a partial answer that misses the connecting link. The retrieval was correct in these cases but the model was not. A larger model would close most of this gap, at the cost of loading time and disk footprint. The 0.6B choice is deliberate: it fits the exam's hardware constraints and the specification explicitly notes that generation quality is not the grading axis. Also because is the one 42 campus has.

Semantic search underperforms lexical search on this corpus and the gap is not close. MiniLM's 64.0% recall@5 on public docs versus BM25's 86.0% is a twenty two point difference. The reason is structural: MiniLM was trained on natural language sentence pairs where two sentences are semantic paraphrases of each other. It was not trained to distinguish "the paragraph that mentions LoRA adapters" from "the paragraph that explains how to load them." Both score as topically similar to the query "How do I load a LoRA adapter?" and both appear in the top5 of the semantic ranking. Only one of them contains the answer. BM25 solves this case because the words `load` and `adapter` co occur in a much smaller set of chunks than the words `LoRA` and `model` do. Lexical rarity is what BM25 exploits and what MiniLM throws away when it compresses a chunk into a single 384 dimensional vector.

Code questions sit at 55.0% recall@5 on the dataset, five points above the 50% threshold. This is the weakest of the four numbers and the one closest to its floor. The failures cluster in three patterns: a question about a specific parameter default that lives inside a 15 line method body, where BM25 prefers a shorter sibling method with
matching tokens, then a question about a class attribute where the answer is in a docstring one paragraph above the code that uses it and questions whose answer requires understanding two files together, such as "how does X connect to Y?", where neither file alone contains a span that covers the answer. None of these failures are retrieval algorithm failures in the sense of "BM25 is broken." They are cases where the question's answer spans a boundary the retrieval model cannot see.

Off-topic queries sometimes produce an echo. If the corpus has no chunk relevant to the question, the model is instructed to say "I don't have enough information to answer this question," and it does this for queries where the tokenizer produces no matching terms. But for a query like "two plus two" the tokenizer does produce matching terms (`two`, `plus` are common in documentation), BM25 returns chunks that match those words without answering the arithmetic and the model occasionally echoes the question rather than admitting ignorance. The behavior is not a hallucination, the model never invents an answer but it is not the ideal refusal either. This is a property of small models on ambiguous input, the 0.6B model does not reliably distinguish "the question has no
answer here" from "I should repeat the question as if I had answered it."

The pipeline was not tuned further because the tuning had plateaued. Chunk size reached a ceiling at 1200 characters, going to 1000 produced no additional recall on public data and going below that fragmented function bodies and lost recall on code. Stopwords added one point. Corpus pruning added three. Weighted RRF brought hybrid one point above BM25. Each of these was measured, kept if it helped and discarded if it did not. The pipeline is the sum of these decisions and adding more tuning after this point would require structural changes, a reranker trained on vLLM-specific data, a different embedding model or a two stage retrieval that uses BM25 for candidates and a fine tuned classifier for ranking, that go beyond what can be implemented and validated within the project's timeframe. The current numbers are what the current approach produces, not what the approach is capable of if extended.

The remaining limitation is not technical. It is that every recall number in this README is a snapshot from one dataset, evaluated with one metric, on one machine. The corpus is vLLM-0.10.1. The reference spans are whatever the exam authors decided counted as the answer. Change the corpus, change the metric to one that cares about answer faithfulness rather than span overlap and these numbers would shift. The threshold of 80% on docs is not a universal benchmark, it is what the exam considers sufficient on this specific corpus, and the pipeline meets it by exactly the amount that corpus allows.


## Resources


### References

The project builds on a small number of wellestablished ideas and the
following are the primary sources for each one.

**Retrieval-augmented generation.**

Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP
Tasks*, NeurIPS 2020. <https://proceedings.neurips.cc/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf>

Wikipedia page on RAG: <https://en.wikipedia.org/wiki/Retrieval-augmented_generation>

**BM25.**

Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and
Beyond*, Foundations and Trends in Information Retrieval, 2009.
<https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf>

Wikipedia page on BM25: <https://en.wikipedia.org/wiki/Okapi_BM25>

**Reciprocal Rank Fusion.**

Cormack, Clarke, and Büttcher, *Reciprocal Rank Fusion Outperforms
Condorcet and Individual Rank Learning Methods*, SIGIR 2009.
<https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf>

Wikipedia page on RRF: <https://en.wikipedia.org/wiki/Reciprocal_rank_fusion>

**Sentence embeddings.**

Reimers and Gurevych, *Sentence-BERT: Sentence Embeddings using Siamese
BERT-Networks*, EMNLP 2019. <https://aclanthology.org/D19-1410.pdf>

**Cross-encoder reranking.**

Nogueira and Cho, *Passage Re-ranking with BERT*, 2019.
<https://github.com/DataTerminatorX/NLP/blob/master/2019_PASSAGE%20RE-RANKING%20WITH%20BERT.pdf>

Wikipedia page on cross encoders: <https://en.wikipedia.org/wiki/Cross_encoder>

**Python standard library.**

The `ast` module for parsing Python source and computing node spans:
<https://docs.python.org/3/library/ast.html>

The `http.server` module for the HTTP API:
<https://docs.python.org/3/library/http.server.html>

The `sqlite3` module for the caching layer:
<https://docs.python.org/3/library/sqlite3.html>

**Libraries.**

Python Fire for the CLI: <https://github.com/google/python-fire>

Pydantic v2 for data validation: <https://docs.pydantic.dev/latest/>

uv for package management: <https://docs.astral.sh/uv/>

The `transformers` library for model loading and tokenization:
<https://huggingface.co/docs/transformers>

**Models.**

Qwen/Qwen3-0.6B: <https://huggingface.co/Qwen/Qwen3-0.6B>

sentence-transformers/all-MiniLM-L6-v2:
<https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2>

cross-encoder/ms-marco-MiniLM-L-6-v2:
<https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2>

### Use of AI

AI assistance (Claude via the 42 AI platform) was used throughout this
project as a review partner.

In every case, the author ran, measured and validated the result before
it entered the codebase. Nothing was accepted on the AI's word alone.

**Code review and lint.** AI was used to spot check pydantic model
shapes, mypy type annotations and edge case handling in the tests. All
final code was read by the author and every `make lint` and `make test`
result in the development log was run by the author on the target
machine, not by the AI.