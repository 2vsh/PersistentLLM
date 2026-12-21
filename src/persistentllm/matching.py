"""URL matching for pages that come back from the browser.

A page the person opens often ends up at a slightly different address than the one
that was blocked: http vs https, with or without "www.", a trailing slash, a
tracking parameter like utm_source, or a redirect that adds a path segment.
These helpers compare URLs after removing those small differences.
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
_PAGINATION_SEGMENT = re.compile(r"^(page|p)?[-_]?\d+$|^page$")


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


def loose_url_match(a: str, b: str) -> bool:
    """Same site, same non-tracking query and same path, or one path is the other plus a
    further segment (a redirect such as /threads/x -> /threads/x/post-1)."""
    pa, pb = _parts(a), _parts(b)
    if pa is None or pb is None:
        return False
    ha, patha, querya = pa
    hb, pathb, queryb = pb
    if ha != hb or querya != queryb:
        return False
    if patha == pathb:
        return True
    short, long_ = (patha, pathb) if len(patha) <= len(pathb) else (pathb, patha)
    if not short or not long_.startswith(short + "/"):
        return False
    # /threads/x/page-2 is another page of the thread, not a redirect of /threads/x.
    first_extra = long_[len(short):].lstrip("/").split("/", 1)[0].lower()
    return not _PAGINATION_SEGMENT.match(first_extra)


def urls_match(a: str, b: str) -> bool:
    if canonical_url(a) == canonical_url(b):
        return True
    return loose_url_match(a, b)
