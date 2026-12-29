"""The Python distributions' versions (ADR-016 §3.10): each moves by semver, set in its
``pyproject.toml`` by the pull request that changes it, never the Cortex release's.

    distributions.py check --base REF --head REF
        The release gate's check, and its candidate twin: a distribution whose files changed since
        the previous release of the line — the highest X.Y.Z tag reachable from REF — while its
        version is one PyPI already holds fails, naming the files and the version to move.
    distributions.py plan --tag TAG --run RUN
        What the publication of a release's tag does with each distribution: build the one whose
        version this release moves — PyPI does not hold it, or holds it since the previous release:
        a run of this publication put it there —, and leave the others alone. The tag alone says
        which index: X.Y.Z goes to PyPI, any other is a candidate, for TestPyPI, where a version PyPI
        does not hold becomes X.Y.Z.devRUN, and a component that moves with its core requires that
        core exactly. A release's image is always asked for: the registry says whether it is there.
    distributions.py set-versions PLAN.json
        Write the plan's versions into the pyproject.toml files, before building.
    distributions.py wheels PLAN.json --out FOLDER
        Build the wheels of the plan, and keep in FOLDER those its index lacks. One it holds is
        compared by its RECORD — the paths and hashes inside —, never by its bytes.
    distributions.py leads TAG
        Whether the image TAG is of a higher version than the one its line's tag, X.Y, names now, whose
        configuration is given on the standard input as ``docker buildx imagetools inspect`` prints it
        with ``--format '{{json .Image}}'``: says true or false. The line's tag moves only to a higher one.

Standard library only, as the release actions are.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

PYPI = "https://pypi.org"
TESTPYPI = "https://test.pypi.org"
RELEASE_TAG = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
IMAGE_TAG = re.compile(rf"{RELEASE_TAG.pattern}-core{RELEASE_TAG.pattern}")
VERSION_LINE = re.compile(r'(?m)^version\s*=\s*"[^"]*"\s*$')


@dataclass(frozen=True)
class Distribution:
    name: str
    pyproject: str
    files: Tuple[str, ...]          # what its wheel is built from, and for the component, its image


DISTRIBUTIONS = (
    Distribution("xodlabs-cortex-core", "core/pyproject.toml", ("core/cortex_core/", "core/README.md")),
    # The core's files do not count for the component: its wheel requires the core by a range.
    # Its Dockerfile and the image's lock do: only its image holds them.
    Distribution("xodlabs-cortex-memory", "memory/pyproject.toml",
                 ("memory/cortex_memory/", "memory/README.md", "memory/Dockerfile", "memory/image.lock")),
)
CORE, MEMORY = DISTRIBUTIONS


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout


def show(root: Path, ref: str, path: str) -> Optional[str]:
    done = subprocess.run(["git", "-C", str(root), "show", f"{ref}:{path}"], capture_output=True, text=True)
    return done.stdout if done.returncode == 0 else None


def project(text: str) -> dict:
    return tomllib.loads(text)["project"]


def version_at(root: Path, ref: str, dist: Distribution) -> Optional[str]:
    text = show(root, ref, dist.pyproject)
    return project(text)["version"] if text else None


def previous_release(root: Path, ref: str, but: str = "") -> Optional[str]:
    """The highest X.Y.Z tag reachable from ``ref``, ``but`` the one being published: the previous
    release of its line."""
    tags = [t for t in git(root, "tag", "--merged", ref).split() if RELEASE_TAG.fullmatch(t) and t != but]
    return max(tags, key=lambda t: tuple(int(p) for p in t.split("."))) if tags else None


def changed(root: Path, since: str, head: str, dist: Distribution) -> List[str]:
    """The distribution's files that changed — its pyproject.toml too, but for its version line."""
    files = [f for f in git(root, "diff", "--name-only", since, head, "--", *dist.files).splitlines() if f]
    before, after = show(root, since, dist.pyproject), show(root, head, dist.pyproject)
    if (before is None) != (after is None) or (before and VERSION_LINE.sub("", before) != VERSION_LINE.sub("", after)):
        files.append(dist.pyproject)
    return sorted(files)


def held(name: str, version: str, index: str = PYPI, opener=urllib.request.urlopen) -> Optional[dict]:
    """The index's record of a version, or None when it holds none."""
    try:
        with opener(f"{index}/pypi/{name}/{version}/json", timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def check(root: Path, base: str, head: str, lookup: Callable[[str, str], Optional[dict]] = held) -> List[str]:
    since = previous_release(root, base)
    if since is None:
        return []
    errors = []
    for dist in DISTRIBUTIONS:
        version = version_at(root, head, dist)
        if version is None:
            continue
        files = changed(root, since, head, dist)
        if files and lookup(dist.name, version) is not None:
            errors.append(f"{dist.name}: {', '.join(files[:5])}{' …' if len(files) > 5 else ''} changed since "
                          f"{since}, but its version {version} is one PyPI already holds — move `version` in "
                          f"{dist.pyproject} (ADR-016 §3.10)")
    return errors


def plan(root: Path, *, tag: str, run: int = 0,
         lookup: Callable[[str, str], Optional[dict]] = held) -> Dict[str, dict]:
    """Per distribution: its version, whether PyPI lacks it, and whether it is built."""
    since = previous_release(root, "HEAD", but=tag)
    dev = None if RELEASE_TAG.fullmatch(tag) else run
    result: Dict[str, dict] = {}
    for dist in DISTRIBUTIONS:
        version = project((root / dist.pyproject).read_text(encoding="utf-8"))["version"]
        moved = lookup(dist.name, version) is None
        again = dev is None and since is not None and version_at(root, since, dist) != version
        result[dist.name] = {"pyproject": dist.pyproject, "version": version, "moved": moved, "build": moved or again,
                             "publish": f"{version}.dev{dev}" if (dev is not None and moved) else version}
    core = result[CORE.name]
    # A component that did not move is the one PyPI serves, whatever its core does: never pinned.
    result[MEMORY.name]["core_pin"] = f"=={core['publish']}" if (
        dev is not None and core["moved"] and result[MEMORY.name]["moved"]) else ""
    result["image_tag"] = f"{result[MEMORY.name]['publish']}-core{core['publish']}"
    major, minor = result[MEMORY.name]["version"].split(".")[:2]
    result["image_line"] = "" if dev is not None else f"{major}.{minor}"
    result["index"] = PYPI if dev is None else TESTPYPI
    return result


def set_versions(root: Path, chosen: Dict[str, dict]) -> None:
    for dist in DISTRIBUTIONS:
        entry = chosen[dist.name]
        path = root / dist.pyproject
        text = VERSION_LINE.sub(f'version = "{entry["publish"]}"', path.read_text(encoding="utf-8"), count=1)
        if dist is MEMORY and entry.get("core_pin"):
            text = re.sub(r'"xodlabs-cortex-core[^"]*"', f'"xodlabs-cortex-core{entry["core_pin"]}"', text, count=1)
        path.write_text(text, encoding="utf-8")


def record(wheel_bytes: bytes) -> List[Tuple[str, str]]:
    """A wheel's RECORD: its paths and their hashes, but for its own line, and for WHEEL's, which
    names the tool that built it and its version."""
    with zipfile.ZipFile(io.BytesIO(wheel_bytes)) as wheel:
        name = next(n for n in wheel.namelist() if n.endswith(".dist-info/RECORD"))
        rows = list(csv.reader(io.StringIO(wheel.read(name).decode("utf-8"))))
    return sorted((row[0], row[1]) for row in rows if row and not row[0].endswith((".dist-info/RECORD", ".dist-info/WHEEL")))


def compare(wheel: Path, index: str = PYPI, opener=urllib.request.urlopen) -> str:
    """``absent``, ``same`` — or raises, when the index holds that version with other contents."""
    parts = wheel.name.split("-")
    name, version = parts[0].replace("_", "-"), parts[1]
    found = held(name, version, index, opener)
    if found is None:
        return "absent"
    urls = [u for u in found.get("urls", []) if u["filename"] == wheel.name]
    if not urls:
        raise SystemExit(f"{name} {version}: {index} holds that version without the wheel {wheel.name} — "
                         "a version is never published twice: move it")
    with opener(urls[0]["url"], timeout=120) as response:
        theirs = record(response.read())
    if theirs != record(wheel.read_bytes()):
        raise SystemExit(f"{name} {version}: {index} holds that version with other contents than this "
                         "build — move the version (ADR-016 §3.10)")
    return "same"


def wheels(root: Path, chosen: Dict[str, dict], out: Path, *, run=subprocess.run,
           opener=urllib.request.urlopen) -> List[str]:
    """Build what the plan builds, and keep in ``out`` what its index lacks; returns their names."""
    out.mkdir(parents=True, exist_ok=True)
    # Reproducible: the tag's commit time, so that a wheel built again is compared by its RECORD.
    env = dict(os.environ, SOURCE_DATE_EPOCH=git(root, "log", "-1", "--format=%ct").strip())
    kept = []
    for dist in DISTRIBUTIONS:
        entry = chosen[dist.name]
        if not entry["build"]:
            print(f"{dist.name} {entry['version']}: not moved by this release, left alone")
            continue
        with tempfile.TemporaryDirectory() as folder:
            run([sys.executable, "-m", "build", "--wheel", "--outdir", folder, str((root / dist.pyproject).parent)],
                check=True, env=env)
            wheel, = Path(folder).glob("*.whl")
            state = compare(wheel, chosen["index"], opener)
            print(f"{wheel.name}: {state} on {chosen['index']}")
            if state == "absent":
                shutil.copy(wheel, out)
                kept.append(wheel.name)
    return kept


def image_version(tag: str) -> Tuple[int, ...]:
    """A release's image tag, ``<component>-core<core>``, as numbers: the component's come first."""
    found = IMAGE_TAG.fullmatch(tag)
    if found is None:
        raise SystemExit(f"{tag!r} is no version of an image, X.Y.Z-coreX.Y.Z")
    return tuple(int(part) for part in found.groups())


def leads(tag: str, named: str) -> bool:
    """Whether ``tag`` is higher than the image ``named`` describes: one configuration, or one by platform."""
    held = json.loads(named)
    images = [held] if "config" in held else list(held.values())
    versions = {((image.get("config") or {}).get("Labels") or {}).get("org.opencontainers.image.version", "")
                for image in images if "config" in image}
    if len(versions) != 1:
        raise SystemExit(f"the image its line's tag names says no version, or several: {sorted(versions)}")
    return image_version(tag) > image_version(versions.pop())


def output(**values: object) -> None:
    """A step's outputs, when a workflow runs this."""
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.writelines(f"{name.replace('_', '-')}={value}\n" for name, value in values.items())


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check")
    c.add_argument("--base", required=True)
    c.add_argument("--head", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--tag", required=True)
    p.add_argument("--run", type=int, required=True)
    p.add_argument("--output", type=Path)
    s = sub.add_parser("set-versions")
    s.add_argument("plan", type=Path)
    w = sub.add_parser("wheels")
    w.add_argument("plan", type=Path)
    w.add_argument("--out", type=Path, required=True)
    sub.add_parser("leads").add_argument("tag")
    args = parser.parse_args(argv)

    if args.command == "check":
        errors = check(args.root, args.base, args.head)
        for error in errors:
            print(f"::error::{error}")
        if not errors:
            print("The distributions' versions: every changed distribution moved its version.")
        return 1 if errors else 0
    if args.command == "plan":
        chosen = plan(args.root, tag=args.tag, run=args.run)
        text = json.dumps(chosen, indent=2)
        print(text)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        image = chosen["index"] == PYPI or any(chosen[dist.name]["build"] for dist in DISTRIBUTIONS)
        output(index=chosen["index"], image_tag=chosen["image_tag"], image_line=chosen["image_line"],
               image=str(image).lower())
        return 0
    if args.command == "set-versions":
        set_versions(args.root, json.loads(args.plan.read_text(encoding="utf-8")))
        return 0
    if args.command == "leads":
        print(str(leads(args.tag, sys.stdin.read())).lower())
        return 0
    output(wheels=len(wheels(args.root, json.loads(args.plan.read_text(encoding="utf-8")), args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
