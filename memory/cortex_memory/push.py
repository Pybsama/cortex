"""The project's sources, as a client sends them, and the push to a server (ADR-016 §3.4).

A push sends committed text only: each file is read from the commit pushed, never from the
working tree. A source is pushed only when its checkout's ``HEAD`` is its ref's commit on the
remote, asked just before, and is the commit the server holds or descends from it. The client
reads the server's list — keys and hashes —, sends the full list with the text of what the server
lacks, and the commit it checked against; the server applies it as a task, or answers ``409``.

A spec is pushed from Cortex's store, once: a project's own copy of it can be edited, and an edit is
no commit.
"""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .client import Client, ClientError
from .sections import split_sections
from .sources import (ProjectSource, Source, commit_tree, cortex_home, extra_sources, git, project_sources, select,
                      source_for, spec_version_of, working_tree)

RETRIES = 3
#: The seconds a remote has to answer: a passphrase may be typed meanwhile.
REMOTE_TIMEOUT = 60
PROJECT_FILES = ("cortex.toml", "cortex.local.toml")


def project_root(start: Path) -> Path:
    """The project at ``start``: the nearest folder above it holding a Cortex file, or ``start``."""
    start = start.resolve()
    for folder in (start, *start.parents):
        if any((folder / name).is_file() for name in PROJECT_FILES):
            return folder
    return start


def resolve(start: Path, sources: Sequence[str] = ()) -> Tuple[Path, List[ProjectSource]]:
    root = project_root(start)
    extra = [Path(p) for p in sources] if sources else extra_sources()
    return root, project_sources(root, extra)


def wire(item: ProjectSource, docs: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """A source as a request names it, with its first role in the project, and the docs roots that
    replace its own (``CORTEX_MEMORY_DOCS``), when they do."""
    source = item.source
    role, alias = item.roles[0] if item.roles else ("", "")
    row = {"id": source.id, "kind": source.kind, "root": source.root, "ref": source.ref,
           "spec_version": source.spec_version, "role": role, "alias": alias}
    return row if docs is None else {**row, "docs": list(docs)}


def narrow(items: Sequence[ProjectSource], layers: Sequence[str] = (), services: Sequence[str] = ()) -> List[ProjectSource]:
    """A layer or a service, turned into the sources to search (§3.8)."""
    if not layers and not services:
        return list(items)
    kept = []
    for item in items:
        for role, alias in item.roles:
            if role in layers or (role == "service" and alias in services):
                kept.append(item)
                break
    return kept


# -- git ---------------------------------------------------------------------------------------

def _git(root: str, *args: str) -> subprocess.CompletedProcess:
    return git(root, *args, encoding="utf-8", errors="replace")


class RemoteSilent(Exception):
    """A remote that did not answer in ``REMOTE_TIMEOUT``."""


def _ask_remote(root: str, *args: str) -> str:
    """What ``git ls-remote ARGS`` prints, nothing when it fails. Past the limit, git is stopped, and what
    it started is left: its output goes to a file, since that process would hold a pipe open. Over
    HTTP it ends by itself, about ten seconds later once connected, and within five minutes when the
    connection or its TLS handshake is what hangs. Over SSH it stays for as long as its connection: nothing
    here ends it when the remote keeps that open and says nothing."""
    with tempfile.TemporaryFile() as out:
        try:
            done = git(root, "-c", "http.lowSpeedLimit=1", "-c", f"http.lowSpeedTime={REMOTE_TIMEOUT + 10}",
                       "ls-remote", *args, stdout=out, stderr=subprocess.DEVNULL, timeout=REMOTE_TIMEOUT)
        except subprocess.TimeoutExpired:
            raise RemoteSilent from None
        out.seek(0)
        return out.read().decode("utf-8", errors="replace") if done.returncode == 0 else ""


def default_branch(root: str) -> Optional[str]:
    done = _git(root, "symbolic-ref", "--quiet", "--short", "refs/remotes/origin/HEAD")
    if done.returncode == 0 and done.stdout.strip().startswith("origin/"):
        return done.stdout.strip()[len("origin/"):]
    for line in _ask_remote(root, "--symref", "origin", "HEAD").splitlines():
        if line.startswith("ref: refs/heads/") and line.endswith("\tHEAD"):
            return line[len("ref: refs/heads/"):-len("\tHEAD")]
    return None


def remote_commit(root: str, branch: str) -> Optional[str]:
    """The ref's commit on the remote, asked now and not fetched: an IDE's fetch or another push would
    write the same ``FETCH_HEAD``, where another branch's commit could then be read."""
    name = f"refs/heads/{branch}"                                 # git also lists the refs that end with it
    lines = _ask_remote(root, "origin", name).splitlines()
    return next((line.split("\t")[0] for line in lines if line.endswith(f"\t{name}")), None)


def head(root: str) -> Optional[str]:
    found = _git(root, "rev-parse", "--verify", "--quiet", "HEAD^{commit}")
    return found.stdout.strip() or None


def descends(root: str, older: str, newer: str) -> Optional[bool]:
    """Whether ``newer`` is ``older`` or descends from it; ``None`` when ``older`` is not here."""
    known = _git(root, "cat-file", "-e", f"{older}^{{commit}}")
    if known.returncode != 0:
        return None
    return _git(root, "merge-base", "--is-ancestor", older, newer).returncode == 0


# -- the push ----------------------------------------------------------------------------------

def listing(tree, *, keep: Dict[Tuple, Tuple[str, str]]) -> List[dict]:
    """The full list of a source's sections, with the text of those the server lacks: ``keep`` gives
    the hash and the class it holds under each key."""
    selection = select(tree)
    sections = []
    for path, cls in selection.files:
        for section in split_sections(path, tree.text(path), cls):
            row = {"path": section.path, "heading": list(section.heading), "occurrence": section.occurrence,
                   "cls": section.cls, "hash": section.hash}
            if keep.get(section.key) != (section.hash, section.cls):
                row["text"] = section.text
            sections.append(row)
    return sections, selection.skipped


def push_source(client: Client, source: Source, *, ref: str, echo: Callable[[str], None]) -> str:
    """Push one source; returns what happened, in a word: pushed, skipped, or up to date."""
    try:
        return _push_source(client, source, ref=ref, echo=echo)
    except RemoteSilent:
        echo(f"{source.id}: skipped — its remote did not answer in {REMOTE_TIMEOUT} s: "
             f"`git -C {source.root} ls-remote origin` asks it again")
        return "skipped"


def _push_source(client: Client, source: Source, *, ref: str, echo: Callable[[str], None]) -> str:
    if source.kind == "local":
        echo(f"{source.id}: skipped — a local source is never pushed")
        return "skipped"
    if source.refused:
        echo(f"{source.id}: skipped — git cannot read this repository: `git -C {source.root} status` says why")
        return "skipped"
    if source.kind == "spec" and source.ref:                     # the project's copy: the release it is one of
        stored = cortex_home() / "versions" / source.spec_version
        if spec_version_of(stored) != source.spec_version or not stored.is_dir():
            echo(f"{source.id}: skipped — the project's copy is never pushed, and Cortex's store does not hold that "
                 "version: `cortex sync` fetches it")
            return "skipped"
        source = source_for(stored)
    attempts = 0
    while True:
        state = client.request("GET", f"/v1/sections?source={_quote(source.id)}", index=True)
        if source.kind == "spec":
            if state["held"]:
                echo(f"{source.id}: held by the server already")
                return "up to date"
            tree, commit, pushed = working_tree(source), "", source
        else:
            branch = ref or default_branch(source.root)
            if not branch:
                echo(f"{source.id}: skipped — its remote's default branch is unknown; set CORTEX_MEMORY_REF")
                return "skipped"
            if state["held"] and state["ref"] != branch:
                echo(f"{source.id}: skipped — the server holds its ref {state['ref']}, not {branch}")
                return "skipped"
            remote = remote_commit(source.root, branch)
            current = head(source.root)
            if remote is None:
                echo(f"{source.id}: skipped — {branch} could not be read from its remote")
                return "skipped"
            if current != remote:
                echo(f"{source.id}: skipped — its checkout is not at {branch}'s commit on the remote "
                     f"({(current or 'none')[:12]} here, {remote[:12]} there)")
                return "skipped"
            if state["held"] and state["commit"]:
                if state["commit"] == current:
                    echo(f"{source.id}: up to date at {current[:12]}")
                    return "up to date"
                ok = descends(source.root, state["commit"], current)
                if ok is None:
                    echo(f"{source.id}: skipped — the server's commit {state['commit'][:12]} is not in this "
                         "checkout's history: fetch it whole (CI: `fetch-depth: 0`)")
                    return "skipped"
                if not ok:
                    echo(f"{source.id}: skipped — {current[:12]} does not descend from the server's "
                         f"{state['commit'][:12]}: an older commit, or a rewritten ref — after a force-push, "
                         f"`cortex-memory index --drop-source {source.id}`, then push again")
                    return "skipped"
            tree, commit = commit_tree(source, current), current
            pushed = replace(source, ref=branch)
        keep = {(s["path"], tuple(s["heading"]), s["occurrence"]): (s["hash"], s["cls"]) for s in state["sections"]}
        sections, skipped = listing(tree, keep=keep)
        body = {"source": {"id": pushed.id, "kind": pushed.kind, "ref": pushed.ref,
                           "spec_version": pushed.spec_version},
                "commit": commit, "expected": state["commit"] if state["held"] else None, "sections": sections,
                "skipped": skipped}
        try:
            task = client.request("POST", "/v1/push", body, index=True, timeout=300.0)
        except ClientError as error:
            if error.status != 409:
                raise
            running = [t for t in client.request("GET", "/v1/status?brief=1", index=True)["tasks"]
                       if t["kind"] == "push" and t["source"] == source.id]
            if running:                    # another pusher's: this one starts from what it leaves
                echo(f"{source.id}: another push of it is running — waiting for it to end")
                client.wait(running[0], index=True)
                continue
            attempts += 1
            if attempts == RETRIES:
                raise
            echo(f"{source.id}: {error} — reading the server's list again")
            continue
        sent = sum(1 for s in sections if "text" in s)
        echo(f"{source.id}: pushing {commit[:12] or source.spec_version} — {len(sections)} sections, "
             f"{sent} sent with their text")
        for path, why in skipped:
            echo(f"  skipped {path}: {why}")
        task = client.wait(task, index=True)
        if task["state"] != "done":
            raise ClientError(0, f"{source.id}: the push failed on the server: {task['error']} — run it again")
        for row in task["reports"]:
            echo(f"  {row['added']} added, {row['updated']} changed, {row['deleted']} removed, "
                 f"{row['unchanged']} unchanged — {row['chunks']} chunks embedded")
        return "pushed"


def _quote(value: str) -> str:
    from urllib.parse import quote
    return quote(value, safe="")
