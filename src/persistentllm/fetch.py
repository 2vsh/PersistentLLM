"""Read web pages and PDFs as text, so the model can use whole sources instead of snippets.

- HTML: visible text with the page title; scripts, styles and navigation dropped.
- PDF: text per page, marked "[page N]". A "#page=42" in the URL or `pages="40-45"` picks pages.
- Reddit threads: the post and its comment tree, via Reddit's public JSON.
- `find`: return only the passages that mention these words, instead of the start of the page.

Only public http(s) addresses are fetched; local and private network addresses are refused.
"""

from __future__ import annotations

import html
import io
import ipaddress
import json
import re
import socket
import urllib.parse
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any, Callable

import httpx

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0 Safari/537.36 PersistentLLM/0.3")
MAX_BYTES = 20 * 1024 * 1024
DEFAULT_CHARS = 12_000
MAX_CHARS = 30_000


@dataclass
class Page:
    url: str
    title: str
    kind: str      # html | pdf | reddit | text
    text: str


class FetchError(Exception):
    pass


# --------------------------------------------------------------------------- safety

def check_public_url(url: str, resolve: Callable[[str], list[str]] | None = None) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise FetchError("Only http(s) addresses can be read.")
    host = parsed.hostname
    resolve = resolve or _resolve
    try:
        addresses = resolve(host)
    except OSError as exc:
        raise FetchError(f"Couldn't find {host}: {exc}") from exc
    for addr in addresses:
        ip = ipaddress.ip_address(addr.split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast \
                or ip.is_unspecified:
            raise FetchError(f"{host} is a local or private address; only public sites can be read.")
    return url.strip()


def _resolve(host: str) -> list[str]:
    return list({info[4][0] for info in socket.getaddrinfo(host, None)})


# --------------------------------------------------------------------------- HTML

_SKIP = {"script", "style", "noscript", "svg", "template", "iframe", "nav", "footer", "form", "button"}
_BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
          "header", "table", "ul", "ol", "blockquote", "pre", "dt", "dd"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag in _BLOCK:
            self.parts.append("\n")
        if tag in ("td", "th"):
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(markup: str) -> tuple[str, str]:
    parser = _TextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception:  # noqa: BLE001 - malformed HTML; use what we have
        pass
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return parser.title.strip(), text.strip()


# --------------------------------------------------------------------------- PDF

def parse_pages(spec: str | None, total: int) -> list[int]:
    """'40-45,48' -> [40..45, 48] (1-based), clipped to the document."""
    if not spec:
        return list(range(1, total + 1))
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, _, b = part.partition("-")
            if a.strip().isdigit() and b.strip().isdigit():
                out.extend(range(int(a), int(b) + 1))
        elif part.isdigit():
            out.append(int(part))
    return [p for p in dict.fromkeys(out) if 1 <= p <= total] or list(range(1, total + 1))


def pdf_to_text(data: bytes, pages: str | None) -> tuple[str, str, int]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise FetchError("PDF support needs the pypdf package.") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        total = len(reader.pages)
        chosen = parse_pages(pages, total)
        chunks = []
        for number in chosen:
            try:
                text = reader.pages[number - 1].extract_text() or ""
            except Exception:  # noqa: BLE001 - one bad page shouldn't sink the document
                text = "(couldn't read this page)"
            chunks.append(f"[page {number}]\n{text.strip()}")
        title = ""
        if reader.metadata and reader.metadata.title:
            title = str(reader.metadata.title)
    except FetchError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise FetchError(f"Couldn't read the PDF: {exc}") from exc
    return title, "\n\n".join(chunks), total


# --------------------------------------------------------------------------- Reddit

def is_reddit_thread(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return (parsed.hostname or "").endswith("reddit.com") and "/comments/" in parsed.path


def reddit_json_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    path = parsed.path.rstrip("/")
    return urllib.parse.urlunparse(("https", "www.reddit.com", path + ".json", "", "limit=200&depth=6", ""))


def reddit_to_text(data: Any) -> tuple[str, str]:
    if not isinstance(data, list) or len(data) < 2:
        raise FetchError("Unexpected Reddit response.")
    post = data[0]["data"]["children"][0]["data"]
    title = post.get("title", "")
    lines = [f"r/{post.get('subreddit', '')} - {title}", f"u/{post.get('author', '?')} "
             f"({post.get('score', 0)} points)", html.unescape(post.get("selftext", "") or "")]
    if post.get("url") and post.get("url") != post.get("permalink"):
        lines.append(f"Link: {post['url']}")
    lines.append("\nComments:")

    def walk(children: list[dict[str, Any]], depth: int) -> None:
        for child in children:
            if child.get("kind") != "t1":
                continue
            c = child["data"]
            body = html.unescape(c.get("body", "") or "").replace("\n", "\n" + "  " * depth + "  ")
            lines.append(f"{'  ' * depth}- u/{c.get('author', '?')} ({c.get('score', 0)}): {body}")
            replies = c.get("replies")
            if isinstance(replies, dict):
                walk(replies.get("data", {}).get("children", []), depth + 1)

    walk(data[1]["data"]["children"], 0)
    return title, "\n".join(lines)


# --------------------------------------------------------------------------- passages

def find_passages(text: str, query: str, max_chars: int, window: int = 700) -> str:
    terms = [t for t in re.findall(r"[\w.-]+", query.lower()) if len(t) > 2]
    if not terms:
        return text[:max_chars]
    lower = text.lower()
    hits: list[tuple[int, int]] = []
    for term in terms:
        for m in re.finditer(re.escape(term), lower):
            hits.append((m.start(), m.end()))
    if not hits:
        return f"(none of these words appear: {', '.join(terms)})\n\n" + text[: max_chars // 3]
    # Score windows by how many distinct terms they contain.
    scored = []
    for start, _ in hits:
        a = max(0, start - window // 2)
        b = min(len(text), a + window)
        chunk = lower[a:b]
        scored.append((sum(1 for t in terms if t in chunk), a, b))
    scored.sort(key=lambda s: (-s[0], s[1]))
    chosen: list[tuple[int, int]] = []
    used = 0
    for _, a, b in scored:
        if any(a < cb and b > ca for ca, cb in chosen):
            continue
        chosen.append((a, b))
        used += b - a
        if used >= max_chars:
            break
    chosen.sort()
    return "\n...\n".join(text[a:b].strip() for a, b in chosen)


# --------------------------------------------------------------------------- fetch

class Fetcher:
    def __init__(self, http: httpx.Client | None = None,
                 resolve: Callable[[str], list[str]] | None = None):
        self.http = http or httpx.Client(timeout=httpx.Timeout(30), follow_redirects=False,
                                         headers={"User-Agent": USER_AGENT})
        self.resolve = resolve
        self._cache: dict[tuple[str, str | None], Page] = {}

    def get(self, url: str, pages: str | None = None) -> Page:
        page_hint = None
        frag = urllib.parse.urlparse(url).fragment
        m = re.search(r"page=(\d+)", frag or "")
        if m and not pages:
            n = int(m.group(1))
            page_hint = f"{max(1, n - 1)}-{n + 3}"
        url = urllib.parse.urldefrag(url)[0]
        key = (url, pages or page_hint)
        if key in self._cache:
            return self._cache[key]

        target = reddit_json_url(url) if is_reddit_thread(url) else url
        ctype, data, encoding = self._get_following_redirects(target)
        decoded = data.decode(encoding or "utf-8", errors="replace")
        if is_reddit_thread(url):
            try:
                title, text = reddit_to_text(json.loads(data))
            except (ValueError, KeyError, IndexError, TypeError, FetchError) as exc:
                raise FetchError(f"Couldn't read the Reddit thread: {exc}") from exc
            page = Page(url, title, "reddit", text)
        elif "pdf" in ctype or data[:5] == b"%PDF-":
            title, text, total = pdf_to_text(data, pages or page_hint)
            page = Page(url, title or url.rsplit("/", 1)[-1], "pdf", f"(PDF, {total} pages)\n{text}")
        elif "html" in ctype or data.lstrip()[:1] == b"<":
            title, text = html_to_text(decoded)
            page = Page(url, title, "html", text)
        elif ctype.startswith("text/") or "json" in ctype:
            page = Page(url, "", "text", decoded)
        else:
            raise FetchError(f"Can't read this kind of file ({ctype or 'unknown type'}).")
        self._cache[key] = page
        return page

    def _get_following_redirects(self, url: str, limit: int = 6) -> tuple[str, bytes, str | None]:
        """GET with redirects checked one by one, so a redirect can't reach a private address."""
        for _ in range(limit):
            check_public_url(url, self.resolve)
            try:
                with self.http.stream("GET", url) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                        url = urllib.parse.urljoin(url, resp.headers["location"])
                        continue
                    if resp.status_code >= 400:
                        raise FetchError(f"The site answered {resp.status_code}.")
                    chunks, size = [], 0
                    for chunk in resp.iter_bytes():
                        size += len(chunk)
                        if size > MAX_BYTES:
                            raise FetchError("The file is too large to read (over 20 MB).")
                        chunks.append(chunk)
                    return (resp.headers.get("content-type", "").lower(), b"".join(chunks),
                            resp.charset_encoding)
            except httpx.HTTPError as exc:
                raise FetchError(f"Couldn't load the page: {exc}") from exc
        raise FetchError("Too many redirects.")


def render(page: Page, find: str | None = None, start: int = 0, max_chars: int = DEFAULT_CHARS) -> str:
    """What the model sees: a header, then the requested slice or the matching passages."""
    max_chars = min(max(int(max_chars or DEFAULT_CHARS), 1000), MAX_CHARS)
    header = f"Title: {page.title or '(none)'}\nURL: {page.url}\nType: {page.kind}, {len(page.text):,} characters\n"
    if find:
        return header + f"Passages mentioning: {find}\n\n" + find_passages(page.text, find, max_chars)
    start = max(int(start or 0), 0)
    body = page.text[start:start + max_chars]
    more = ""
    if start + max_chars < len(page.text):
        more = (f"\n\n[{len(page.text) - start - max_chars:,} more characters. Call fetch_page again with "
                f"start={start + max_chars}, or use find to jump to what you need.]")
    return header + "\n" + body + more
