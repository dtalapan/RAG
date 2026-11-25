"""Local HTTP API for the RAG pipeline (stdlib only)."""

from __future__ import annotations
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from src.caching import (
    CACHE_DB_FILENAME,
    get_cached_results,
    index_fingerprint,
    set_cached_results,
)
from src.generation import answer_question
from src.indexing import load_index
from src.retrieval import ScoredChunk, bm25_search


class RagRequestHandler(BaseHTTPRequestHandler):
    _index: dict[str, Any] | None = None
    _cache_path: Path | None = None
    _index_fp: str = ""
    server_version = "RagHTTP/1.0"


    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": message})

    def _read_json_body(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None
        if length <= 0:
            return None
        try:
            raw = self.rfile.read(length)
            parsed = json.loads(raw)
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, dict):
            return None
        return parsed

    def _parse_query_params(self) -> dict[str, str]:
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)
        return {k: v[0] for k, v in qs.items() if v}

    def _run_search(self, query: str, k: int) -> list[ScoredChunk]:
        idx = self._index
        if idx is None:
            raise RuntimeError("index not loaded")
        if self._cache_path is not None:
            cached = get_cached_results(
                self._cache_path, self._index_fp, query, k
            )
            if cached is not None:
                return cached
        results = bm25_search(idx, query, k)
        if self._cache_path is not None:
            set_cached_results(
                self._cache_path, self._index_fp, query, k, results
            )
        return results

    def _handle_health(self) -> None:
        self._send_json(
            200, {"status": "ok", "version": self.server_version}
        )

    def _handle_info(self) -> None:
        idx = self._index
        if idx is None:
            self._send_error_json(503, "index not loaded")
            return
        self._send_json(
            200,
            {
                "version": idx.get("version"),
                "n_docs": idx.get("n_docs"),
                "max_chunk_size": idx.get("max_chunk_size"),
            },
        )

    def _handle_ready(self) -> None:
        try:
            from src.generation import _load_model

            _load_model()
        except Exception as exc:
            self._send_error_json(500, f"model load failed: {exc}")
            return
        self._send_json(200, {"status": "ready"})

    def _handle_search(self, query: str, k: int) -> None:
        try:
            results = self._run_search(query, k)
        except Exception as exc:
            self._send_error_json(500, f"search failed: {exc}")
            return
        self._send_json(
            200,
            {
                "query": query,
                "k": k,
                "retrieved_sources": [
                    r.source.model_dump() for r in results
                ],
            },
        )

    def _handle_answer(self, query: str, k: int) -> None:
        try:
            results = self._run_search(query, k)
        except Exception as exc:
            self._send_error_json(500, f"search failed: {exc}")
            return
        sources = [r.source for r in results]
        try:
            text = answer_question(
                query, sources, cache_path=self._cache_path
            )
        except Exception as exc:
            self._send_error_json(500, f"generation failed: {exc}")
            return
        self._send_json(
            200,
            {
                "query": query,
                "k": k,
                "answer": text,
                "retrieved_sources": [s.model_dump() for s in sources],
            },
        )

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        params = self._parse_query_params()
        if parsed.path == "/health":
            self._handle_health()
            return
        if parsed.path == "/info":
            self._handle_info()
            return
        if parsed.path == "/ready":
            self._handle_ready()
            return
        if parsed.path in ("/search", "/answer"):
            query = params.get("q", "").strip()
            if not query:
                self._send_error_json(
                    400, "missing or empty 'q' parameter"
                )
                return
            k = _parse_k(params.get("k"))
            if parsed.path == "/search":
                self._handle_search(query, k)
            else:
                self._handle_answer(query, k)
            return
        self._send_error_json(404, f"unknown path: {parsed.path}")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in ("/search", "/answer"):
            self._send_error_json(404, f"unknown path: {parsed.path}")
            return
        body = self._read_json_body()
        if body is None:
            self._send_error_json(
                400, "body must be a JSON object"
            )
            return
        query = str(body.get("query", "")).strip()
        if not query:
            self._send_error_json(
                400, "missing or empty 'query' field"
            )
            return
        k = _parse_k(str(body.get("k", 10)))
        if parsed.path == "/search":
            self._handle_search(query, k)
        else:
            self._handle_answer(query, k)

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(
            f"[http] {self.address_string()} {fmt % args}\n"
        )


def _parse_k(raw: str | None) -> int:
    if raw is None:
        return 10
    try:
        k = int(raw)
    except ValueError:
        return 10
    return max(0, k)


def make_server(
    host: str, port: int, index_path: Path
) -> ThreadingHTTPServer:
    index = load_index(index_path)
    RagRequestHandler._index = index
    RagRequestHandler._index_fp = index_fingerprint(index_path)
    RagRequestHandler._cache_path = index_path / CACHE_DB_FILENAME
    return ThreadingHTTPServer((host, port), RagRequestHandler)


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    index_path: Path = Path("data/processed"),
) -> None:
    server = make_server(host, port, index_path)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"Serving on http://{actual_host}:{actual_port}",
        file=sys.stderr,
    )
    print(
        "Endpoints: /health /info /ready /search /answer",
        file=sys.stderr,
    )
    print("Press Ctrl+C to stop.", file=sys.stderr)
    try:
        server.serve_forever()
    finally:
        server.server_close()
