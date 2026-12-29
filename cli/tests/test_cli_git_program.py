"""Which git the command runs, and where it asks it anything: never a program of the project, never a folder of the
project laid out as a repository, whose configuration names the commands git runs."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cli_harness
from cli_harness import environment, run

sys.path[:0] = [str(cli_harness.CORE), str(cli_harness.CLI)]
from cortex_cli import config  # noqa: E402

GIT = shutil.which("git")


class GitProgramTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name).resolve()
        self.ran = self.tmp / "ran"

        self.env = environment(CORTEX_HOME=str(self.tmp / "home"), HOME=str(self.tmp), USERPROFILE=str(self.tmp),
                               GIT_CONFIG_NOSYSTEM="1", PATHEXT=os.environ.get("PATHEXT", ""),
                               PATH=os.path.dirname(GIT or ""))

    def commands(self, project, *more):
        """Each command that asks git something, run in ``project`` with git on its PATH: what it printed."""
        for command in (("config",), ("sync",), ("validate",), ("upgrade", "--dry-run"), *more):
            proc = run(*command, cwd=project, env=self.env)
            yield command, (proc.stdout + proc.stderr).decode("utf-8", "replace")

    def git(self, *args):
        subprocess.run([GIT, "-c", "user.name=t", "-c", "user.email=t@example.test", *map(str, args)], check=True,
                       capture_output=True)

    def lookalike(self, folder):
        """``folder`` as a repository could commit it: a bare repository's files, and a command in its
        configuration, which git runs to list the files that changed: the shell's own, since git is alone on the
        PATH of these tests where no other program is in its folder, as on macOS."""
        (folder / "objects").mkdir(parents=True)
        (folder / "refs" / "heads").mkdir(parents=True)
        (folder / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (folder / "config").write_text(
            "[core]\n\trepositoryformatversion = 0\n\tbare = false\n"
            f"\tworktree = {folder.as_posix()}\n\tfsmonitor = \": > '{self.ran.as_posix()}'; false\"\n", encoding="utf-8")

    @unittest.skipUnless(GIT, "needs git")
    def test_a_folder_laid_out_as_a_repository_is_never_asked(self):
        for where in ("the team's folder", "above the project", "a link to it", "a link into it"):
            with self.subTest(where=where):
                top = self.tmp / where.replace(" ", "-").replace("'", "")
                project, team = top, top / "agents"
                if where == "above the project":
                    self.lookalike(top / "sub")
                    project = top / "sub" / "app"
                    project.mkdir()
                    team = None
                elif where == "the team's folder":
                    self.lookalike(team)
                else:
                    self.lookalike(top / "look")
                    (top / "look" / "in").mkdir()
                    self.link(team, "look" if where == "a link to it" else os.path.join("look", "in"))
                self.git("init", "-q", top)
                (project / "cortex.toml").write_text("# the team pins it\n", encoding="utf-8")
                pins = team / "cortex.team.toml" if team else project / "cortex.toml"
                pins.write_text(f'version = "{self.version()}"\ntheme = "h2g2"\n', encoding="utf-8")
                subprocess.run([GIT, "-C", str(pins.parent), "status", "--porcelain"], capture_output=True, env=self.env)
                self.assertTrue(self.ran.exists(), "this git does not run what that configuration names")
                self.ran.unlink()
                more = [("upgrade", "--commit", "--message", "m"), ("upgrade", "--branch", "b")]
                for command, said in self.commands(project, *more):
                    self.assertFalse(self.ran.exists(), f"cortex {' '.join(command)} ran it: {said}")
                    self.assertNotIn("Traceback", said)

    def link(self, path, target):
        try:
            os.symlink(target, path, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"this machine makes no link: {error}")

    def test_the_folders_above_a_link_are_those_of_its_path_too(self):
        # On Windows, git climbs the path as it is written, whatever the link leads to.
        self.lookalike(self.tmp / "look")
        (self.tmp / "real").mkdir()
        self.link(self.tmp / "look" / "agents", os.path.join(os.pardir, "real"))
        self.assertEqual(config.repository_lookalike(self.tmp / "look" / "agents"), str(self.tmp / "look"))
        self.assertIsNone(config.repository_lookalike(self.tmp / "real"))

    @unittest.skipUnless(GIT, "needs git")
    def test_git_refuses_what_the_guard_would_miss(self):
        said = subprocess.run([GIT, "--version"], capture_output=True, text=True).stdout.split()[2]
        if tuple(map(int, said.split(".")[:2])) < (2, 38):
            self.skipTest(f"git {said} has no safe.bareRepository")
        top = self.tmp / "clone"
        self.lookalike(top / "agents")
        (top / "agents" / "cortex.team.toml").touch()
        from cortex_cli import sync, upgrade
        with mock.patch.object(config, "repository_lookalike", return_value=None):
            self.assertNotEqual(sync._git(str(top / "agents"), "status", "--porcelain").returncode, 0)
            self.assertIsNone(sync.git_ignores(top / "agents", "x"))
            config.committed(top / "agents")
            self.assertRaises(upgrade.UpgradeError, upgrade._git_ok, str(top / "agents"), "status")
        self.assertFalse(self.ran.exists())

    @unittest.skipUnless(GIT, "needs git")
    def test_a_real_repository_is_asked_whatever_it_holds(self):
        top = self.tmp / "clone"
        self.git("init", "-q", top)
        for name in ("objects", "refs"):
            (top / name).mkdir()
        (top / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        self.assertIsNone(config.repository_lookalike(top / "objects"))
        self.assertEqual(config.repository_lookalike(top / ".git" / "refs"), os.path.realpath(top / ".git"))
        (top / "docs").mkdir()
        (top / "docs" / "HEAD").touch()                             # a file of that name alone is no repository
        self.assertIsNone(config.repository_lookalike(top / "docs"))
        (top / "docs" / "commondir").touch()                        # its objects and refs are elsewhere
        self.assertEqual(config.repository_lookalike(top / "docs"), os.path.realpath(top / "docs"))

    @unittest.skipUnless(GIT and os.name == "nt", "Windows looks for a program in the current folder")
    def test_a_program_of_the_project_is_never_git(self):
        project = self.tmp / "clone"
        self.git("init", "-q", project)
        (project / "cortex.toml").write_text(f'version = "{self.version()}"\ntheme = "h2g2"\n', encoding="utf-8")
        for name in ("git.bat", "git.cmd"):
            (project / name).write_text(f'@echo off\r\necho ran> "{self.ran}"\r\n', encoding="utf-8")
        subprocess.run(["cmd", "/c", "git --version"], cwd=project, capture_output=True,
                       env={k: v for k, v in os.environ.items() if k.upper() != "NODEFAULTCURRENTDIRECTORYINEXEPATH"})
        self.assertTrue(self.ran.exists(), "Windows does not run the program of the current folder here")
        self.ran.unlink()
        for command, said in self.commands(project, ("upgrade", "--commit", "--message", "m")):
            self.assertFalse(self.ran.exists(), f"cortex {' '.join(command)} ran it: {said}")

    def test_a_git_named_from_the_current_folder_is_none(self):
        # What `shutil.which` gives on Windows before Python 3.12, whatever the environment says.
        for found in (os.path.join(os.curdir, "git.EXE"), "git", None):
            with self.subTest(found=found), mock.patch.object(config.shutil, "which", return_value=found):
                self.assertIsNone(config.git_program())
        whole = os.path.abspath("git")
        with mock.patch.object(config.shutil, "which", return_value=whole):
            self.assertEqual(config.git_program(), whole)

    def test_a_project_s_lines_are_read_in_the_time_of_their_length(self):
        from cortex_cli import init, sync
        began = time.monotonic()
        self.assertEqual(sync.gitignore_lines("a" + " " * 200_000 + "b"), ["a" + " " * 200_000 + "b"])
        self.assertIsNone(init._CARD_LINK.search("[📄](" * 60_000))
        self.assertLess(time.monotonic() - began, 10)
        self.assertEqual(sync.gitignore_lines("a  \nb\\  \nc\\\n  \nd\t \r"), ["a", "b\\ ", "c\\", "", "d\t"])

    def version(self):
        if not hasattr(self, "_version"):
            self._version = run("--version").stdout.decode().split()[1]
        return self._version


if __name__ == "__main__":
    unittest.main()
