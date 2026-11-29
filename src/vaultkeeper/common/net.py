"""Checks on configured URLs, shared by the chat client and the embedding client."""

from __future__ import annotations

from urllib.parse import urlsplit

import httpx2


def url_problem(url: str) -> str | None:
    """Why `url` is not an acceptable provider endpoint, or None. The message never repeats the URL
    (it could hold credentials)."""
    if any(ord(c) < 33 or ord(c) == 127 for c in url):
        return "contains spaces or control characters"
    try:
        parts = urlsplit(url)
        parts.port  # raises ValueError for a bad port
    except ValueError:
        return "is not a valid URL"
    if parts.scheme not in ("http", "https"):
        return "must start with http:// or https://"
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        return "must not contain embedded credentials (put the key in the _API_KEY variable)"
    if not parts.hostname:
        return "has no host"
    if parts.query or parts.fragment:
        return "must not contain a query string or fragment"
    try:
        httpx2.URL(url)  # the parser the SDK's transport will use (IDNA hosts, ports, ...)
    except Exception:  # InvalidURL and friends; their messages quote the URL, so never reuse them
        return "is not a valid URL for the HTTP client"
    return None
