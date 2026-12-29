# Publishing the memory engine

What a release publishes for the memory engine, and the steps outside the repository that a
maintainer takes once, before the first publication. The rules are in
[ADR-016](../adr/ADR-016-memory-engine.md) §3.10.

## What a release does

| When | What |
|---|---|
| A pull request into `main` or a line | The release gate refuses it when a distribution's files changed since the previous release of the line while its version is one PyPI already holds (`.github/actions/distributions/`). |
| A candidate's run (`release.yml`) | The same check, on the `release/**` branch, before any draft. |
| A release `X.Y.Z` is published | `memory-publish.yml` waits for the release guard's run on the tag, then publishes to PyPI each version this release moves. Run again, it compares those PyPI already holds by their `RECORD`; a version an earlier release published is left alone. It pushes the image, attests it, then tags it, unless its tag is there. |
| A pre-release `X.Y.Z-rc.N` is published | The same, on TestPyPI: each moved distribution is published as `X.Y.Z.dev<run>`, and the image under the candidate's tag only. |

**The tag alone chooses the index, never the release's *pre-release* box**: `X.Y.Z` goes to PyPI, box
ticked or not, and PyPI never takes a version twice. Any other tag goes to TestPyPI.

Wheels and the image are attested, and never attached to the release. A failed publication burns
nothing: run the workflow again on the same tag, and it skips what is already there.

## The image's base

The image starts from Python's, named by its digest in `memory/Dockerfile`: what a pull request tests is
what a release publishes. Nothing moves that digest by itself, Debian's security fixes included. **Take
the newest one with each version of the component**, and in between for a flaw that touches the image:

```bash
docker buildx imagetools inspect python:3.12-slim-trixie | grep -m1 Digest
```

Write it after the `@` of `PYTHON`, with the Python version it holds before it. The Dockerfile is one of
the component's files: a new base is published with a new version of the component.

## Before the first publication

These steps are taken in the services' settings, never in the repository. Each is a maintainer's
step:

1. **Have `xodlabs-cortex-core` exist on the index.** On PyPI it does, since #86. On TestPyPI, upload a
   placeholder by hand, once: the empty wheel, version `0.0.0`, that the step *Build the placeholder of
   its name* of `.github/workflows/pypi.yml` builds, run at the root with `DISTRIBUTION=core` and
   `GITHUB_OUTPUT=/dev/null`, then `python3 -m twine upload --repository testpypi dist/*.whl`, with a
   token of a TestPyPI account.
2. **Add the trusted publisher to that project's settings**, on PyPI and on TestPyPI. It names:
   - the repository: `xod-labs/cortex`;
   - the workflow: `memory-publish.yml`;
   - the environment: `pypi`.
3. **Add the same publisher for `xodlabs-cortex-memory`, as a pending one**, on both. Its first
   publication creates the project, and the two projects then share the publisher. The name is not
   reserved until then.
4. **Let the `pypi` environment's deployment policy admit the release tags**, beside `main`: a rule of
   type *tag*, with the pattern `[0-9]*.[0-9]*.[0-9]*`. It admits the candidates' tags too.
5. **After the image's first push, make its package on the GitHub Container Registry
   (`ghcr.io/xod-labs/cortex-memory`) public**, and link it to this repository.

In that order: an index refuses a second *pending* publisher with the same repository, workflow and
environment, even for another project.

Until step 4 is done, the publication's `publish` job fails at the environment's gate. Nothing else
is affected: run the workflow again on the tag once the policy admits it.
