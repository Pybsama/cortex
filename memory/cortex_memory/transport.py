"""Requests that carry a secret in a header — an embedder's key, a qdrant server's (ADR-016 §3.6)."""

from __future__ import annotations


def header_secret(value: str, name: str) -> str:
    """A key as a header carries it, without the line end an ``echo`` or a file leaves after it. One
    that no header can carry is refused here, by its name: HTTP libraries quote it in their errors."""
    value = value.strip()
    if not (value.isascii() and value.isprintable()):
        raise ValueError(f"{name} holds a character that an HTTP header cannot carry: write it again, on one line")
    return value


def reason(error: BaseException) -> str:
    """Why a request failed: the system's words, or the error's type. Never a library's message,
    which may quote a header or a URL."""
    cause = getattr(error, "reason", None)
    cause = cause if isinstance(cause, BaseException) else error
    return cause.strerror if isinstance(cause, OSError) and cause.strerror else type(cause).__name__
