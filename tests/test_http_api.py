"""Integration tests for the HTTP API.

Spawns a real server on a free port, hits it with http.client,
shuts it down. Fast (~1-2s per test) because the fake index is tiny.
"""

from __future__ import annotations
import gzip
import json
import socket
import threading
from http.client import HTTPConnection
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlparse
import pytest
from src.http_api import make_server
from src.indexing import INDEX_FILENAME, INDEX_VERSION


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        return int(port)


def _write_fake_index(tmp_path: Path) -> None:
    index = {
        "version": INDEX_VERSION,
        "max_chunk_size": 1000,
        "n_docs": 2,
        "avg_doc_length": 2.0,
        "chunks": [
            {
                "file_path": "a.py",
                "first_character_index": 0,
                "last_character_index": 11,
                "text": "hello world",
            },
            {
                "file_path": "b.py",
                "first_character_index": 0,
                "last_character_index": 13,
                "text": "goodbye world",
            },
        ],
        "doc_lengths": [2, 2],
        "inverted_index": {
            "hello": [[0, 1]],
            "world": [[0, 1], [1, 1]],
            "goodbye": [[1, 1]],
        },
    }
    with gzip.open(
        tmp_path / INDEX_FILENAME, "wt", encoding="utf-8"
    ) as fh:
        json.dump(index, fh)


@pytest.fixture()
def server_url(tmp_path: Path) -> Iterator[str]:
    _write_fake_index(tmp_path)
    port = _free_port()
    server = make_server("127.0.0.1", port, tmp_path)
    thread = threading.Thread(
        target=server.serve_forever, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def _get(
    url: str, path: str
) -> tuple[int, dict[str, Any]]:
    parsed = urlparse(url)
    host = parsed.hostname
    port = parsed.port
    assert host is not None, "URL has no hostname"
    assert port is not None, "URL has no port"
    conn = HTTPConnection(host, port, timeout=5)
    conn.request("GET", path)
    resp = conn.getresponse()
    body = json.loads(resp.read())
    conn.close()
    return resp.status, body


def _post(
    url: str, path: str, payload: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    parsed = urlparse(url)
    host = parsed.hostname
    port = parsed.port
    assert host is not None, "URL has no hostname"
    assert port is not None, "URL has no port"
    conn = HTTPConnection(host, port, timeout=5)
    raw = json.dumps(payload).encode("utf-8")
    conn.request(
        "POST",
        path,
        body=raw,
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    body = json.loads(resp.read())
    conn.close()
    return resp.status, body


def test_health(server_url: str) -> None:
    status, body = _get(server_url, "/health")
    assert status == 200
    assert body["status"] == "ok"


def test_info(server_url: str) -> None:
    status, body = _get(server_url, "/info")
    assert status == 200
    assert body["n_docs"] == 2


def test_search_get(server_url: str) -> None:
    status, body = _get(server_url, "/search?q=hello&k=1")
    assert status == 200
    assert body["query"] == "hello"
    assert len(body["retrieved_sources"]) == 1
    assert body["retrieved_sources"][0]["file_path"] == "a.py"


def test_search_post(server_url: str) -> None:
    status, body = _post(
        server_url, "/search", {"query": "world", "k": 5}
    )
    assert status == 200
    assert body["query"] == "world"
    assert len(body["retrieved_sources"]) >= 1


def test_search_missing_query(server_url: str) -> None:
    status, body = _get(server_url, "/search")
    assert status == 400
    assert "error" in body


def test_post_bad_json(server_url: str) -> None:
    parsed = urlparse(server_url)
    host = parsed.hostname
    port = parsed.port
    assert host is not None, "URL has no hostname"
    assert port is not None, "URL has no port"
    conn = HTTPConnection(host, port, timeout=5)
    conn.request(
        "POST",
        "/search",
        body=b"not json",
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    assert resp.status == 400
    conn.close()


def test_unknown_path(server_url: str) -> None:
    status, body = _get(server_url, "/nope")
    assert status == 404
    assert "error" in body


def test_k_zero_returns_empty(server_url: str) -> None:
    status, body = _get(server_url, "/search?q=hello&k=0")
    assert status == 200
    assert body["retrieved_sources"] == []
