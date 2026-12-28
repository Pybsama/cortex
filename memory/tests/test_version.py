"""The component's version is its distribution's, a candidate's development one included (§3.10)."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from support import ROOT, write


class VersionTest(unittest.TestCase):
    def version(self, *path):
        path = os.pathsep.join([*map(str, path), str(ROOT / "memory"), str(ROOT / "core")])
        # -S: nothing of the machine's own packages, where the component may be installed
        return subprocess.run([sys.executable, "-S", "-c", "import cortex_memory; print(cortex_memory.__version__)"],
                              env=dict(os.environ, PYTHONPATH=path), capture_output=True, text=True, check=True).stdout.strip()

    def test_the_version_is_the_one_installed(self):
        self.assertEqual(self.version(), "0+source")
        with tempfile.TemporaryDirectory() as folder:
            write(Path(folder), {"xodlabs_cortex_memory-0.2.0.dev41.dist-info/METADATA":
                                 "Metadata-Version: 2.4\nName: xodlabs-cortex-memory\nVersion: 0.2.0.dev41\n"})
            self.assertEqual(self.version(folder), "0.2.0.dev41")


if __name__ == "__main__":
    unittest.main()
