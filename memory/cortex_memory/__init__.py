"""The memory engine of Cortex (ADR-016): the bench, the indexer, the qdrant backend, the embedders,
and the `cortex-memory` command and its service."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("xodlabs-cortex-memory")       # the one published: a candidate's is its own
except PackageNotFoundError:
    __version__ = "0+source"                              # run from a checkout, never installed
