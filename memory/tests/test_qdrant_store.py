"""The qdrant backend beside its contract: what it says of a server that fails (ADR-016 §3.5)."""

import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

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
        payload = b'{"result": {"collections": []}, "status": "ok", "time": 0.0}'
        self.send_response(200)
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


if __name__ == "__main__":
    unittest.main()
