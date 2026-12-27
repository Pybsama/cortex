"""The client's requests (ADR-016 §3.8), against a server of the test's own: where a token goes."""

import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import support  # noqa: F401 — the import path

from cortex_memory import client as client_module
from cortex_memory.client import Client, ClientError
from cortex_memory.settings import load


class Recorder(HTTPServer):
    """Answers what it is told to, and keeps what it was asked: (method, path, headers)."""

    def __init__(self, status=200, body=b"{}", headers=()):
        self.asked, answer = [], (status, body, dict(headers))
        self.slow = threading.Event()                 # cleared: an answer waits for it
        self.slow.set()

        class Handler(BaseHTTPRequestHandler):
            def answer(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.server.asked.append((self.command, self.path, dict(self.headers)))
                self.server.slow.wait(30)
                self.send_response(answer[0])
                for name, value in {"Content-Length": str(len(answer[1])), **answer[2]}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(answer[1])
            do_GET = do_POST = answer

            def log_message(self, *args):
                pass

        super().__init__(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server_port}"
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def handle_error(self, *args):
        pass                                          # a client that stopped waiting

    def close(self):
        self.slow.set()
        self.shutdown()
        self.server_close()


class ServerCase(unittest.TestCase):
    def server(self, **answer) -> Recorder:
        server = Recorder(**answer)
        self.addCleanup(server.close)
        return server


class JoinTest(ServerCase):
    """A record is dropped when its service is gone, never when it is slow: it still holds the store."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = load({"CORTEX_MEMORY_HOME": folder.name})
        self.record = Path(folder.name) / "service.json"

    def join(self, port, instance="x"):
        self.record.write_text(json.dumps({"pid": os.getpid(), "port": port, "token": "t", "instance": instance}))
        with mock.patch.object(client_module, "PING_TIMEOUT", 0.3):
            return client_module._join(self.settings, locked=True)

    def test_a_service_slow_to_answer_keeps_its_record(self):
        service = self.server(body=json.dumps({"instance": "x"}).encode())
        service.slow.clear()
        with self.assertRaises(ClientError) as caught:
            self.join(service.server_port)
        self.assertIn(f"process {os.getpid()}", str(caught.exception))
        self.assertTrue(self.record.exists())
        service.slow.set()
        self.assertIsNotNone(self.join(service.server_port))
        self.assertEqual({path for _, path, _ in service.asked}, {"/v1/status?brief=1"})

    def test_a_record_no_service_answers_for_is_dropped(self):
        service = self.server(body=json.dumps({"instance": "another"}).encode())
        for port in (support.free_port(), service.server_port):
            self.assertIsNone(self.join(port))
            self.assertFalse(self.record.exists())


class RequestTest(ServerCase):
    def test_a_loopback_token_never_goes_through_a_proxy(self):
        proxy, service = self.server(status=502), self.server(body=json.dumps({"instance": "x"}).encode())
        with mock.patch.dict("os.environ", {"http_proxy": proxy.url, "no_proxy": "", "NO_PROXY": ""}):
            for base in (service.url, service.url.replace("127.0.0.1", "localhost")):
                self.assertEqual(Client(base, "secret").request("GET", "/v1/status"), {"instance": "x"})
            self.assertEqual(proxy.asked, [])
            # a team's server is reached as the machine's other addresses are
            with self.assertRaises(ClientError):
                Client("http://memory.example.test", "secret").request("GET", "/v1/status")
            self.assertEqual([path for _, path, _ in proxy.asked], ["http://memory.example.test/v1/status"])

    def test_a_token_is_never_sent_where_a_redirect_leads(self):
        elsewhere = self.server()
        service = self.server(status=302, headers={"Location": elsewhere.url + "/v1/status"})
        with self.assertRaises(ClientError) as caught:
            Client(service.url, "secret").request("GET", "/v1/status")
        self.assertEqual(caught.exception.status, 302)
        self.assertIn("redirects", str(caught.exception))
        self.assertEqual(elsewhere.asked, [])

    def test_an_answer_that_is_no_service_s_is_one_line(self):
        page, cut = self.server(body=b"<html>Welcome</html>"), self.server(headers={"Content-Length": "999"})
        for base in (page.url, cut.url, "http://127.0.0.1:port"):
            with self.subTest(base=base), self.assertRaisesRegex(ClientError, "as a cortex-memory service does"):
                Client(base, "secret").request("GET", "/v1/status")
        with self.assertRaisesRegex(ClientError, "is no URL"):
            Client("http://[::1", "secret")
        half = self.server(status=502, headers={"Content-Length": "999"})
        with self.assertRaises(ClientError) as failed:
            Client(half.url, "secret").request("GET", "/v1/status")
        self.assertEqual(failed.exception.status, 502)
        quoting = self.server(status=404, body=b'{"error": "no route for Bearer secret"}')
        with self.assertRaisesRegex(ClientError, "^no route for Bearer …$"):
            Client(quoting.url, "secret").request("GET", "/v1/status")


if __name__ == "__main__":
    unittest.main()
