"""What a push asks of a source's remote (ADR-016 §3.4): a remote that does not answer holds it no longer
than its limit, and no other source."""

import os
import socket
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import support  # the import path, first

from cortex_memory import push
from cortex_memory.sources import Source


class SilentRemoteTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name).resolve()
        silent = socket.create_server(("127.0.0.1", 0))        # it takes a connection, and never says a word
        self.addCleanup(silent.close)
        self.at = f"127.0.0.1:{silent.getsockname()[1]}"
        self.enterContext(mock.patch.object(push, "REMOTE_TIMEOUT", 1))
        self.enterContext(mock.patch.dict(os.environ, {"no_proxy": "*", "GIT_CONFIG_NOSYSTEM": "1"}))

    def test_a_remote_that_never_answers_skips_its_source_alone(self):
        for number, (url, known) in enumerate(((f"http://{self.at}/r.git", False), (f"http://{self.at}/r.git", True),
                                               (f"git://{self.at}/r.git", False))):
            root = support.repository(self.base / str(number), {"docs/a.md": "# A"}, origin=url)
            if known:                                          # the branch is known here: its commit alone is asked
                support.git(root, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
            lines, client, began = [], mock.Mock(), time.monotonic()
            client.request.return_value = {"held": False, "commit": None, "sections": []}
            with self.subTest(url=url, known=known):
                source = Source("example.test/a/r", "git", root.as_posix(), "local:x")
                self.assertEqual(push.push_source(client, source, ref="", echo=lines.append), "skipped")
                self.assertLess(time.monotonic() - began, 10)
                self.assertEqual(lines, [f"example.test/a/r: skipped — its remote did not answer in 1 s: "
                                         f"`git -C {source.root} ls-remote origin` asks it again"])
                self.assertEqual([call.args[0] for call in client.request.call_args_list], ["GET"], "nothing is sent")

    def test_a_remote_that_answers_is_read(self):
        work = support.with_remote(self.base, {"docs/a.md": "# A"})
        support.git(work, "remote", "set-head", "origin", "--delete")
        with mock.patch.object(push, "REMOTE_TIMEOUT", 60):
            self.assertEqual(push.default_branch(str(work)), "main")
            self.assertEqual(push.remote_commit(str(work), "main"), support.git(work, "rev-parse", "HEAD"))
            support.git(work, "remote", "set-url", "origin", str(self.base / "gone"))
            self.assertIsNone(push.default_branch(str(work)))
            self.assertIsNone(push.remote_commit(str(work), "main"))


if __name__ == "__main__":
    unittest.main()
