"""The client's requests (ADR-016 §3.8), against a server of the test's own: where a token goes."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import support  # noqa: F401 — the import path

from cortex_memory.client import Client, ClientError


class Recorder(HTTPServer):
    """Answers what it is told to, and keeps what it was asked: (method, path, headers)."""

    def __init__(self, status=200, body=b"{}", headers=()):
        self.asked, answer = [], (status, body, dict(headers))

        class Handler(BaseHTTPRequestHandler):
            def answer(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.server.asked.append((self.command, self.path, dict(self.headers)))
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

    def close(self):
        self.shutdown()
        self.server_close()


class RequestTest(unittest.TestCase):
    def server(self, **answer) -> Recorder:
        server = Recorder(**answer)
        self.addCleanup(server.close)
        return server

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


if __name__ == "__main__":
    unittest.main()
