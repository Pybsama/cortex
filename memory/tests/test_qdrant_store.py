"""The qdrant backend beside its contract: what it says of a server that fails (ADR-016 §3.5)."""

import json
import os
import socket
import sys
import tempfile
import threading
import unittest
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "memory"))
sys.path.insert(0, str(ROOT / "core"))

from cortex_core.vectors import VectorStoreError                           # noqa: E402

try:
    import qdrant_client  # noqa: F401
    from cortex_memory.qdrant_store import QdrantVectorStore
except ImportError:
    QdrantVectorStore = None


class _Server(BaseHTTPRequestHandler):
    """Answers as a qdrant server holding no collection."""
    seen = []

    def log_message(self, *args):
        pass

    def do_GET(self):
        type(self).seen.append(self.headers.get("api-key"))
        payload, status = b'{"result": {"collections": []}, "status": "ok", "time": 0.0}', 200
        if self.path.startswith("/collections/"):
            payload, status = f"{self.headers.get('api-key')} may not read {self.path}".encode(), 403
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@unittest.skipIf(QdrantVectorStore is None, "qdrant-client is not installed")
class ServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _Server)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_no_error_shows_the_key(self):
        self.assertEqual(QdrantVectorStore(url=self.url, api_key="SECRET\n").collections(), [])
        self.assertEqual(_Server.seen[-1], "SECRET")
        with self.assertRaises(VectorStoreError) as refused:
            QdrantVectorStore(url=self.url, api_key="SECRET\nsecond line").collections()
        self.assertNotIn("SECRET", str(refused.exception))
        store = QdrantVectorStore(url=self.url, api_key="SECRET")
        said = RuntimeError("Invalid header value b'SECRET'")                  # whatever the client's libraries say
        with mock.patch.object(store.client._client, "get_collections", side_effect=said), \
                self.assertRaises(VectorStoreError) as failed:
            store.collections()
        self.assertIn("get_collections failed — RuntimeError", str(failed.exception))

    def test_a_server_s_failure_is_a_store_error(self):
        store = QdrantVectorStore(url=self.url, api_key="SECRET")
        for work in (lambda: store.count("c"), lambda: store.drop_collection("c"),
                     lambda: store.ensure_collection("c", model_id="m", dimension=2, sparse=True)):
            with self.assertRaises(VectorStoreError) as failed:
                work()
            self.assertIn("answered 403: … may not read /collections/c", str(failed.exception))
        with self.assertRaises(VectorStoreError) as unreachable:
            QdrantVectorStore(url="http://user:SECRET@127.0.0.1:9").collections()
        self.assertIn("127.0.0.1:9", str(unreachable.exception))
        self.assertIn("refused", str(unreachable.exception))
        self.assertNotIn("SECRET", str(unreachable.exception))

    def test_a_server_that_does_not_answer_timed_out(self):
        silent = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(silent.close)
        store = QdrantVectorStore(url=f"http://127.0.0.1:{silent.getsockname()[1]}")
        store.client._client.http.client._client.timeout = 0.2
        with self.assertRaises(VectorStoreError) as failed:
            store.collections()
        self.assertIn("get_collections failed — timed out", str(failed.exception))

    def test_a_proxy_never_stands_before_a_server_of_this_machine(self):
        _Server.seen.clear()
        with socket.create_server(("127.0.0.1", 0)) as proxy, warnings.catch_warnings():
            warnings.simplefilter("ignore")                    # the client's version check, where it is made
            proxy.settimeout(1)                                # that check runs in a thread
            there = f"http://127.0.0.1:{proxy.getsockname()[1]}"
            with mock.patch.dict(os.environ, {"http_proxy": there, "HTTP_PROXY": there, "no_proxy": "", "NO_PROXY": ""}):
                store = QdrantVectorStore(url=self.url, api_key="SECRET")
                store.collections()
                self.assertTrue(store.client._client.http.client._client.trust_env, "SSL_CERT_FILE still counts")
                with self.assertRaises(TimeoutError, msg="nothing knocked at the proxy"):
                    proxy.accept()
        self.assertEqual(_Server.seen, ["SECRET"])


class _Recorder(_Server):
    """Answers as a qdrant server that takes every change, and records it. ``held``: its one collection,
    as qdrant describes it, or ``None``."""
    changes, held = [], None

    def do_PUT(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).changes.append((self.path, body))
        self.answer(True if self.path.count("/") == 2 else {"operation_id": 0, "status": "completed"})

    def do_GET(self):
        self.answer({"exists": self.held is not None} if self.path.endswith("/exists") else self.held)

    def answer(self, result):
        payload = json.dumps({"result": result, "status": "ok", "time": 0.0}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@unittest.skipIf(QdrantVectorStore is None, "qdrant-client is not installed")
class RequestsTest(unittest.TestCase):
    INDEXES = {"kind": "keyword", "ref": "keyword", "class": "keyword", "source": {"type": "keyword", "is_tenant": True}}

    def setUp(self):
        self.recorder = type("Recorder", (_Recorder,), {"changes": []})
        server = ThreadingHTTPServer(("127.0.0.1", 0), self.recorder)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_address[1]}"

    def indexed(self, wait):
        """The fields that were asked to be indexed, each request with ``wait``."""
        asked = [(path, body) for path, body in self.recorder.changes if path.startswith("/collections/c/index")]
        self.assertEqual({path for path, _ in asked}, {f"/collections/c/index?wait={wait}"} if asked else set())
        return {body["field_name"]: body["field_schema"] for _, body in asked}

    def test_a_collection_whose_creation_was_cut_short_gets_the_indexes_it_lacks(self):
        described = {"status": "green", "optimizer_status": "ok", "segments_count": 1, "config": {
            "params": {"vectors": {"dense": {"size": 1, "distance": "Cosine"}}},
            "hnsw_config": {"m": 16, "ef_construct": 100, "full_scan_threshold": 10000},
            "optimizer_config": {"deleted_threshold": 0.2, "vacuum_min_vector_number": 1000, "default_segment_number": 0,
                                 "flush_interval_sec": 5},
            "metadata": {"model_id": "m", "dimension": 1, "sparse": False}}}
        for there in ((), ("kind", "source"), tuple(self.INDEXES)):
            with self.subTest(there=there):
                self.recorder.changes.clear()
                self.recorder.held = {**described, "payload_schema": {
                    name: {"data_type": "keyword", "points": 0} for name in there}}
                QdrantVectorStore(url=self.url).ensure_collection("c", model_id="m", dimension=1, sparse=False)
                self.assertEqual(self.indexed("false"), {name: schema for name, schema in self.INDEXES.items() if name not in there})
                self.assertFalse([path for path, _ in self.recorder.changes if "/index" not in path])

    def test_a_new_collection_on_a_server_indexes_its_filters_and_takes_points_by_pages(self):
        from cortex_core.vectors import Point
        store = QdrantVectorStore(url=self.url)
        store.ensure_collection("c", model_id="m", dimension=1, sparse=False)
        store.upsert("c", [Point(str(i), (1.0,), None, {}) for i in range(600)])
        self.assertEqual(self.indexed("true"), self.INDEXES)
        pages = [len(body["points"]) for path, body in self.recorder.changes if path.startswith("/collections/c/points")]
        self.assertEqual(pages, [256, 256, 88])


@unittest.skipIf(QdrantVectorStore is None, "qdrant-client is not installed")
class FolderTest(unittest.TestCase):
    def test_a_folder_that_cannot_be_opened_is_a_store_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            held = QdrantVectorStore(path=str(Path(tmp) / "held"))
            with self.assertRaises(VectorStoreError) as second:
                QdrantVectorStore(path=str(Path(tmp) / "held"))
            self.assertIn("already accessed", str(second.exception))
            del second                    # it holds the lock's file open, and Windows deletes no open file
            held.close()
            with self.assertRaises(VectorStoreError) as closed:
                held.collections()
            self.assertIn("closed", str(closed.exception))
            (Path(tmp) / "file").write_text("", encoding="utf-8")
            with self.assertRaises(VectorStoreError):
                QdrantVectorStore(path=str(Path(tmp) / "file"))


if __name__ == "__main__":
    unittest.main()
