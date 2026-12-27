"""Requests that carry a secret in a header — an embedder's key, a qdrant server's (ADR-016 §3.6)."""

from __future__ import annotations

import contextlib
import ipaddress
import socket
import urllib.parse
import urllib.request


def header_secret(value: str, name: str) -> str:
    """A key as a header carries it, without the line end an ``echo`` or a file leaves after it. One
    that no header can carry is refused here, by its name: HTTP libraries quote it in their errors."""
    value = value.strip()
    if not (value.isascii() and value.isprintable()):
        raise ValueError(f"{name} holds a character that an HTTP header cannot carry: write it again, on one line")
    return value


def address(url: str, name: str) -> str:
    """An endpoint's URL, refused when it names no host or holds a secret, which errors would show."""
    try:
        parsed = urllib.parse.urlsplit(url)
        known = parsed.scheme in ("http", "https") and bool(parsed.hostname) and parsed.port != 0
    except ValueError:                                   # an IPv6 address left open, a port that is no number
        known = False
    if not known or any(mark in url for mark in "@?#"):
        raise ValueError(f"{name} is http(s)://host[:port][/path], with no user, password or query in it")
    return url.rstrip("/")


def reason(error: BaseException) -> str:
    """Why a request failed: the system's words, or the error's type. Never a library's message,
    which may quote a header or a URL."""
    cause = error
    while cause is not None:
        if isinstance(cause, OSError) and (cause.strerror or isinstance(cause, TimeoutError)):
            return cause.strerror or "timed out"
        inner = getattr(cause, "reason", None) or getattr(cause, "source", None)      # urllib's, qdrant's
        cause = inner if isinstance(inner, BaseException) else cause.__cause__ or cause.__context__
    return type(error).__name__


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is an error, never followed: urllib would send the headers, the secret among them,
    to whatever host it names."""

    def redirect_request(self, *args, **kwargs):
        return None


def loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def here(url: str) -> bool:
    """Whether ``url`` names this machine, however it is written: ``127.1``, ``localhost.``, a name
    under ``.localhost``, or ``0.0.0.0``, which a connection takes for it."""
    host = (urllib.parse.urlsplit(url).hostname or "").rstrip(".")
    with contextlib.suppress(OSError):
        host = socket.inet_ntoa(socket.inet_aton(host))
    return loopback(host) or host in ("0.0.0.0", "::") or host.endswith(".localhost")


def opener(url: str) -> urllib.request.OpenerDirector:
    """What sends a secret to the host of ``url`` alone: no redirect is followed and, for an address
    of this machine, no proxy asked, whose loopback is not this machine's."""
    handlers = [NoRedirect]
    if here(url):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers)
