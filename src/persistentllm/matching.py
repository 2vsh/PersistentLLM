"""URL matching for pages that come back from the browser.

A page the person opens often ends up at a slightly different address than the one
that was blocked: http vs https, with or without "www.", a trailing slash, a
tracking parameter like utm_source, or a redirect to a post in the same thread.
These helpers compare URLs after removing those small differences. A shared start is not
enough: /products and /products/bumper are different pages.
"""

from __future__ import annotations

import re
import urllib.parse

TRACKING_EXACT = frozenset({
    "fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid", "igsh",
    "yclid", "srsltid", "twclid", "ttclid", "_hsenc", "_hsmi", "mkt_tok", "vero_id",
    "wickedid", "oly_enc_id", "oly_anon_id", "rb_clickid", "s_cid", "ref_src", "ref_url",
    "spm", "scm",
})
TRACKING_PREFIXES = ("utm_", "pk_", "mtm_", "hsa_", "mc_", "ga_")
_POST_SEGMENT = re.compile(r"/post-\d+")
_REDDIT_THREAD = re.compile(r"(/r/[^/]+/comments/[^/]+)/[^/]+", re.I)


def is_tracking_param(name: str) -> bool:
    low = name.lower()
    return low in TRACKING_EXACT or low.startswith(TRACKING_PREFIXES)


def _parts(url: str) -> tuple[str, str, str] | None:
    """(host, path, sorted query) with small differences removed, or None if not http(s)."""
    try:
        parsed = urllib.parse.urlsplit(url.strip())
        if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
            return None
        host = parsed.hostname.lower().rstrip(".")
        if host.startswith("www."):
            host = host[4:]
        port = parsed.port
    except ValueError:
        return None
    if port and port not in (80, 443):
        host = f"{host}:{port}"
    path = parsed.path or ""
    if len(path) > 1:
        path = path.rstrip("/")
    if path == "/":
        path = ""
    if host == "reddit.com" or host.endswith(".reddit.com"):
        thread = _REDDIT_THREAD.fullmatch(path)   # the title after the thread id is optional
        if thread:
            path = thread.group(1)
    pairs = [(k, v) for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
             if not is_tracking_param(k)]
    pairs.sort()
    query = urllib.parse.urlencode(pairs)
    return host, path, query


def canonical_url(url: str) -> str:
    """A key that is equal for URLs that differ only in scheme, www, trailing slash,
    fragment, tracking parameters or query parameter order."""
    parts = _parts(url)
    if parts is None:
        return url.strip()
    host, path, query = parts
    return host + path + ("?" + query if query else "")


def urls_match(a: str, b: str) -> bool:
    """Whether two URLs are the same page."""
    return canonical_url(a) == canonical_url(b)


def loose_url_match(opened: str, listed: str) -> bool:
    """Whether opening `listed` could have ended at `opened`: the same page, or a redirect to a
    post in that thread (/threads/x -> /threads/x/post-1)."""
    a, b = _parts(opened), _parts(listed)
    if a is None or b is None or a[0] != b[0] or a[2] != b[2]:
        return False
    if a[1] == b[1]:
        return True
    return bool(b[1]) and a[1].startswith(b[1]) and bool(_POST_SEGMENT.fullmatch(a[1][len(b[1]):]))
