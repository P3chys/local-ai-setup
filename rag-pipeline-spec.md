# Local RAG Pipeline for IT Project Documentation — Implementation Spec

## Goal

Build a fully local Retrieval-Augmented Generation (RAG) system that indexes IT project
documentation (API specs, usage examples, definitions, architecture notes) and answers
natural-language questions about API usage, terminology, and cross-feature interactions
(e.g. "how does the rate limiter interact with retry logic in the payments API").

Target machine: MacBook M4 Pro, 48GB unified memory, macOS.

## Hard constraints

1. No prebuilt/unaudited binaries. Every model-serving component must be **built from
   source from its public GitHub/PyPI source** (source distributions that compile locally
   are fine; prebuilt wheels/binaries are not).
2. Implementation language: **Python**.
3. Model inference (`llama-cpp-python`) must run **natively on macOS**, not inside a
   container, so it can use Metal GPU acceleration (`GGML_METAL=on`, `n_gpu_layers=-1`).
   Podman on macOS runs in a Linux VM with no GPU passthrough — do not put the inference
   server inside a container.
4. Podman is used **only** for the vector database (Qdrant), which has no GPU dependency.
5. Everything must run fully offline after initial model/dependency download — no calls to
   external LLM APIs at runtime.

## Architecture

```
macOS host (native, Metal-accelerated)
├── llama-cpp-python server — generation model (port 8080)
├── llama-cpp-python server — embedding model (port 8081)
├── sentence-transformers CrossEncoder reranker (in-process, MPS device)
├── ingestion / indexing script (LlamaIndex)
├── folder watcher (watchdog) — auto re-index on file change
└── query script / CLI

Podman (Linux VM, arm64)
└── Qdrant container — vector store (port 6333)
```

## Components to implement

### 1. Environment setup script (`setup.sh`)

- Installs `llama-cpp-python[server]` from source with Metal enabled:
  `CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python[server] --no-cache-dir --force-reinstall`
- Installs `llama-index`, `llama-index-vector-stores-qdrant`, `llama-index-llms-openai-like`,
  `llama-index-embeddings-openai-like`, `qdrant-client`, `sentence-transformers`, `watchdog`,
  `huggingface-hub`.
- Downloads GGUF models via `huggingface-cli download` into `./models/`:
  - `Qwen/Qwen3-30B-A3B-Instruct-2507-GGUF` (quant: `q4_k_m`) — generation model
  - `nomic-ai/nomic-embed-text-v1.5-GGUF` (quant: `Q8_0`) — embedding model
- Fails loudly with a clear message if `cmake` or a C++ compiler toolchain is missing.

### 2. Podman service (`podman-compose.yml`)

- Single service: `qdrant` (image `docker.io/qdrant/qdrant:latest`), port 6333 exposed,
  named volume for persistent storage.
- Include a `README` snippet: `podman machine start && podman-compose up -d`.

### 3. Model server launcher scripts

- `scripts/start_generation_server.sh`: launches
  `python -m llama_cpp.server --model ./models/qwen3-30b-a3b-instruct-2507-q4_k_m.gguf --n_gpu_layers -1 --n_ctx 32768 --port 8080`
- `scripts/start_embedding_server.sh`: launches the same module against the nomic-embed
  GGUF file with `--embedding true --port 8081`.
- Both scripts should run in the foreground by default, with a `--daemon` flag option that
  backgrounds the process and writes a PID file to `./run/`.

### 4. Ingestion pipeline (`ingest.py`)

- Configures LlamaIndex `Settings.llm` (`OpenAILike`, base URL `http://localhost:8080/v1`)
  and `Settings.embed_model` (`OpenAILikeEmbedding`, base URL `http://localhost:8081/v1`).
- Connects to Qdrant at `localhost:6333`, collection name `it_project_docs`.
- Loads documents recursively from a configurable `./project_docs/` directory using
  `SimpleDirectoryReader`.
- Parses documents with `MarkdownNodeParser` so structural boundaries (headers, code
  blocks) are preserved — API signatures and their descriptions must not be split across
  chunks.
- Assigns a **stable `ref_doc_id` derived from the file's resolved path** (SHA-256 hash) to
  every node from that file, so re-ingesting a changed file overwrites its old vectors
  instead of duplicating them.
- Supports two run modes: `--full` (wipe collection and reindex everything) and
  `--file <path>` (index/update a single file).
- Prints a summary of files processed and node counts.

### 5. Folder watcher (`watch.py`)

- Uses `watchdog.observers.Observer` on `./project_docs/` (recursive).
- On file create/modify: re-run the single-file indexing logic from `ingest.py`
  (`index.delete_ref_doc(doc_id, delete_from_docstore=True)` followed by
  `index.insert_nodes(new_nodes)`).
- On file delete: call `index.delete_ref_doc(doc_id, delete_from_docstore=True)`.
- Debounce rapid repeated save events (e.g. editors that write multiple times per save)
  with a short delay (~500ms) so a single edit doesn't trigger duplicate reindex work.
- Log every index/remove action with timestamp and file path to stdout and to
  `./logs/watch.log`.

### 6. Reranker module (`reranker.py`)

- Loads `sentence_transformers.CrossEncoder("BAAI/bge-reranker-v2-m3", device="mps")` once
  at import time (singleton pattern, not reloaded per query).
- Exposes `rerank(query: str, nodes: list, top_n: int = 5) -> list`: scores each
  (query, node_content) pair and returns the top `top_n` nodes sorted by score descending.
- Falls back to `device="cpu"` gracefully with a warning if `mps` is unavailable.

### 7. Query engine (`query.py`)

- Retrieves broadly first (`similarity_top_k=15`) via the LlamaIndex retriever, then
  reranks down to `top_n=5` using `reranker.rerank`.
- Builds a prompt that:
  - Includes only the reranked context chunks, separated clearly (e.g. `---`).
  - Explicitly instructs the model: **"Answer only using the context below. If the
    context doesn't fully explain how these components interact, say so explicitly rather
    than guessing."**
  - Ends with the user's question.
- Sends the prompt to `Settings.llm.complete()` and prints/returns the response.
- Exposes a simple CLI: `python query.py "How does X interact with Y?"`.

### 8. (Optional, only if time permits) FastAPI wrapper (`api.py`)

- Single `POST /query` endpoint accepting `{"question": "..."}`, returning
  `{"answer": "...", "sources": [...]}` where `sources` lists the file paths of the
  reranked chunks actually used.
- Should reuse the same query logic as `query.py`, not duplicate it.

## Non-functional requirements

- All file paths (models dir, docs dir, logs dir) configurable via a single `config.py` or
  `.env` file — no hardcoded absolute paths.
- Idempotent setup: re-running `setup.sh` or `ingest.py --full` should not error out or
  duplicate data.
- Clear README covering: prerequisites (Xcode command line tools for `cmake`/C++ compiler,
  Podman installed), setup order, and how to run each component (which processes need to
  stay running: both model servers, Qdrant container, optionally the watcher).
- No secrets/API keys required anywhere in the stack (everything is local; use `"none"` as
  the placeholder API key for OpenAI-compatible clients).

## Suggested repo layout

```
.
├── setup.sh
├── podman-compose.yml
├── config.py
├── scripts/
│   ├── start_generation_server.sh
│   └── start_embedding_server.sh
├── ingest.py
├── watch.py
├── reranker.py
├── query.py
├── api.py                # optional
├── project_docs/         # user's IT documentation lives here
├── models/                # downloaded GGUF files (gitignored)
├── logs/
└── README.md
```

## Acceptance criteria

- [ ] `setup.sh` completes and produces a working `llama-cpp-python` install with Metal
      enabled (verify via a log line showing Metal backend initialized when the server starts).
- [ ] `podman-compose up -d` brings up Qdrant reachable at `localhost:6333`.
- [ ] `ingest.py --full` indexes a sample `project_docs/` folder into Qdrant without errors.
- [ ] `query.py "..."` returns a grounded answer citing content from the indexed docs.
- [ ] Editing a file in `project_docs/` while `watch.py` is running updates the index
      without creating duplicate vectors (verify by checking Qdrant point count before/after
      an edit-only change).
- [ ] Deleting a file in `project_docs/` removes its vectors from Qdrant.
- [ ] A query about how two documented components interact returns either a grounded
      answer or an explicit "not covered in the docs" response — never a fabricated answer.
