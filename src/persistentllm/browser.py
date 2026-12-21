"""Fallback page reader: open a blocked page in visible Chrome through Playwright.

Optional extra (`pip install -e ".[browser]"`). Uses the installed Chrome (`channel="chrome"`)
with its own saved profile inside PersistentLLM's data folder, never the person's everyday
Chrome profile. Read-only: it opens pages, scrolls, clicks only "read more" style buttons
that are not submit buttons, follows a same-site "next page" link, and the request guard
aborts every request that is not GET or HEAD.

Safety: every request the browser makes (not only the first URL) is checked, so redirects
and subresources can't reach local or private addresses. Bot-check pages are detected by
title, visible text and challenge elements; their text is never returned as page content.
"""

from __future__ import annotations

import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from . import storage
from .fetch import (BLOCKED_STATUSES, BlockedError, FetchError, Page, UnsafeUrlError, challenge_reason,
                    check_public_url, clean_text)
from .matching import canonical_url

WAIT_SECONDS = 20.0        # how long to wait for real content / a check to clear
POLL_SECONDS = 0.5
SITE_PAUSE_SECONDS = 1.5   # short pause between pages on the same site
SETTLE_SECONDS = 0.25
MAX_PAGES = 3              # a thread and up to two "next page" pages
SCROLL_STEPS = 3


class BrowserUnavailableError(FetchError):
    """Playwright (the optional browser extra) isn't installed."""


class BrowserError(FetchError):
    """Visible Chrome couldn't start or stopped working."""


READ_JS = r"""/*pllm:read*/ () => {
  const body = document.body;
  const text = body ? (body.innerText || '') : '';
  const el = document.querySelector(
    '#challenge-running, #challenge-form, #challenge-stage, #cf-challenge-running, ' +
    '#cf-please-wait, #cf-wrapper');
  const challenge = !!(el && el.getClientRects().length > 0);
  // The status of the page showing now: a check page (403) can reload itself into the real page.
  const nav = performance.getEntriesByType('navigation')[0];
  return {title: document.title || '', text: text, ready: document.readyState || '',
          challenge: challenge, status: (nav && nav.responseStatus) || 0};
}"""

SCROLL_JS = r"""/*pllm:scroll*/ () => {
  const step = Math.max((window.innerHeight || 800) * 0.9, 400);
  const height = document.body ? document.body.scrollHeight : 0;
  window.scrollTo(0, Math.min(height, (window.scrollY || 0) + step));
  return true;
}"""

EXPAND_JS = r"""/*pllm:expand*/ () => {
  const ok = /^(show more|read more|see more|load more|view more|expand|more replies|show replies|view all comments|show more comments)$/i;
  let clicked = 0;
  for (const el of document.querySelectorAll('button, summary, [role="button"]')) {
    const label = (el.innerText || el.textContent || '').trim();
    if (!label || label.length > 30 || !ok.test(label)) continue;
    if (el.disabled) continue;
    if ((el.tagName || '').toLowerCase() === 'button' && (el.type || '').toLowerCase() === 'submit') continue;
    if (el.dataset && el.dataset.pllmClicked) continue;
    if (el.dataset) el.dataset.pllmClicked = '1';
    try { el.click(); clicked++; } catch (e) {}
    if (clicked >= 8) break;
  }
  return clicked;
}"""

NEXT_JS = r"""/*pllm:next*/ () => {
  const link = document.querySelector('link[rel="next"], a[rel="next"]');
  if (link && link.href) return link.href;
  for (const a of document.querySelectorAll('a')) {
    if (!a.href) continue;
    const label = (a.innerText || a.textContent || '').trim().toLowerCase().replace(/\s+/g, ' ');
    if (label === 'next' || label === 'next page' || label === 'next »' || label === 'next >' ||
        label === '›' || label === '»') return a.href;
  }
  return '';
}"""


def _site_key(url: str) -> str:
    host = (urllib.parse.urlparse(url).hostname or "").lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


class BrowserReader:
    def __init__(self, profile_dir: str | Path | None = None,
                 resolve: Callable[[str], list[str]] | None = None,
                 wait_seconds: float = WAIT_SECONDS, poll_seconds: float = POLL_SECONDS,
                 site_pause: float = SITE_PAUSE_SECONDS, settle_seconds: float = SETTLE_SECONDS,
                 sleep: Callable[[float], Any] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 channel: str = "chrome", headless: bool = False,
                 playwright_factory: Callable[[], Any] | None = None,
                 max_pages: int = MAX_PAGES, scroll_steps: int = SCROLL_STEPS):
        self.profile_dir = Path(profile_dir) if profile_dir else storage.app_dir() / "browser-profile"
        base = storage.app_dir().resolve()
        target = self.profile_dir.resolve()
        if target == base or base not in target.parents:
            raise ValueError("The browser profile must be its own folder inside PersistentLLM's data folder.")
        self.resolve = resolve
        self.wait_seconds = wait_seconds
        self.poll_seconds = poll_seconds
        self.site_pause = site_pause
        self.settle_seconds = settle_seconds
        self.sleep = sleep
        self.clock = clock
        self.channel = channel
        self.headless = headless
        self.playwright_factory = playwright_factory
        self.max_pages = max_pages
        self.scroll_steps = scroll_steps
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._last_at: dict[str, float] = {}

    # ---------------------------------------------------------------- public

    def get(self, url: str) -> Page:
        url = url.strip()
        check_public_url(url, self.resolve)
        site = _site_key(url)
        with self._site_lock(site):
            last = self._last_at.get(site)
            if last is not None:
                wait = self.site_pause - (self.clock() - last)
                if wait > 0:
                    (self.sleep or time.sleep)(wait)
            try:
                return self._fetch_in_browser(url)
            finally:
                self._last_at[site] = self.clock()

    def _pause(self, page: Any, seconds: float) -> None:
        """Wait while the page keeps loading. time.sleep would freeze Playwright's request guard,
        and with it every request the page is making."""
        if self.sleep is not None:
            self.sleep(seconds)
            return
        try:
            page.wait_for_timeout(seconds * 1000)
        except Exception:  # noqa: BLE001 - page closed or crashed
            time.sleep(seconds)

    # ---------------------------------------------------------------- setup

    def _site_lock(self, site: str) -> threading.Lock:
        with self._locks_guard:
            if site not in self._locks:
                self._locks[site] = threading.Lock()
            return self._locks[site]

    def _start_playwright(self) -> Any:
        if self.playwright_factory is not None:
            return self.playwright_factory()
        try:
            from playwright.sync_api import sync_playwright
        except Exception as exc:  # noqa: BLE001 - optional dependency
            raise BrowserUnavailableError(
                'Playwright isn\'t installed. Install the optional extra: pip install -e ".[browser]"'
            ) from exc
        try:
            return sync_playwright().start()
        except Exception as exc:  # noqa: BLE001
            raise BrowserError(f"Playwright couldn't start: {exc}") from exc

    def _request_guard(self, state: dict[str, Any]) -> Callable[..., None]:
        def guard(route: Any, *args: Any) -> None:
            req = getattr(route, "request", None) or (args[0] if args else None)
            if req is None:
                try:
                    route.continue_()
                except Exception:  # noqa: BLE001
                    pass
                return
            method = str(getattr(req, "method", "GET") or "GET").upper()
            if method not in ("GET", "HEAD"):
                state["blocked_methods"].append((method, str(getattr(req, "url", ""))))
                self._abort(route)
                return
            req_url = str(getattr(req, "url", "") or "")
            scheme = urllib.parse.urlparse(req_url).scheme.lower()
            if scheme not in ("http", "https"):
                if scheme in ("data", "blob", "about"):
                    try:
                        route.continue_()
                    except Exception:  # noqa: BLE001
                        pass
                else:
                    self._abort(route)
                return
            host = (urllib.parse.urlparse(req_url).hostname or "").lower()
            allowed = state["hosts"].get(host)
            if allowed is None:
                probe = f"https://[{host}]/" if ":" in host else f"https://{host}/"
                try:
                    check_public_url(probe, self.resolve)
                    allowed = True
                except (FetchError, ValueError):
                    allowed = False
                state["hosts"][host] = allowed
            if not allowed:
                state["private"].append(req_url)
                is_doc = getattr(req, "resource_type", "") == "document"
                check = getattr(req, "is_navigation_request", None)
                if callable(check) and check():
                    is_doc = True
                if is_doc:
                    state["private_doc"].append(req_url)
                self._abort(route)
                return
            try:
                route.continue_()
            except Exception:  # noqa: BLE001
                pass
        return guard

    @staticmethod
    def _abort(route: Any) -> None:
        try:
            route.abort("blockedbyclient")
        except Exception:  # noqa: BLE001
            pass

    # ---------------------------------------------------------------- one page

    def _fetch_in_browser(self, url: str) -> Page:
        pw = self._start_playwright()
        context = None
        try:
            try:
                context = pw.chromium.launch_persistent_context(
                    user_data_dir=str(self.profile_dir),
                    channel=self.channel,
                    headless=self.headless,
                    service_workers="block",
                    accept_downloads=False,
                )
            except Exception as exc:  # noqa: BLE001
                raise BrowserError(f"Couldn't start visible Chrome ({self.channel}): {exc}") from exc
            state: dict[str, Any] = {"private": [], "private_doc": [], "blocked_methods": [],
                                     "hosts": {}}
            context.route("**/*", self._request_guard(state))
            pages = list(getattr(context, "pages", None) or [])
            page = pages[0] if pages else context.new_page()

            visited: set[str] = set()
            parts: list[str] = []
            title = ""
            current = url
            page_number = 0
            while current and page_number < self.max_pages:
                visited.add(canonical_url(current) or current)
                try:
                    final_url, status, info = self._load(page, current, state)
                except UnsafeUrlError:
                    raise
                except FetchError:
                    if page_number == 0:
                        raise
                    break
                self._browse(page)
                if state["private_doc"]:
                    raise UnsafeUrlError("The browser tried to open a local or private address; refused.")
                after_url = str(getattr(page, "url", "") or final_url)
                self._check_page_url(after_url)
                after = self._read(page)
                refusal = self._refusal(after, status) if after is not None else ""
                if after is None or refusal:
                    if page_number == 0:
                        raise BlockedError(refusal or "The page couldn't be read in Chrome.", url=url,
                                           status=status)
                    break
                page_title = str(after.get("title") or info.get("title") or "").strip()
                text = clean_text(str(after.get("text") or ""))
                if not text.strip():
                    if page_number == 0:
                        raise BlockedError("The page had no readable text in Chrome.", url=url, status=status)
                    break
                if page_number == 0:
                    title = page_title
                parts.append(text if page_number == 0 else f"[page {page_number + 1}]\n{text}")
                page_number += 1
                if page_number >= self.max_pages:
                    break
                nxt = self._next_url(page)
                if not nxt or (canonical_url(nxt) or nxt) in visited:
                    break
                if _site_key(nxt) != _site_key(url):
                    break
                try:
                    check_public_url(nxt, self.resolve)
                except FetchError:
                    break
                current = nxt

            if not parts:
                raise BlockedError("The page had no readable text in Chrome.", url=url)
            return Page(url=url, title=title, kind="html", text="\n\n".join(parts), via="browser")
        finally:
            if context is not None:
                try:
                    context.close()
                except Exception:  # noqa: BLE001
                    pass
            try:
                pw.stop()
            except Exception:  # noqa: BLE001
                pass

    def _check_page_url(self, url: str) -> None:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme in ("http", "https"):
            check_public_url(url, self.resolve)
        elif url not in ("", "about:blank"):
            raise FetchError(f"The browser went to an unsupported address ({url[:80]}).")

    def _load(self, page: Any, url: str, state: dict[str, Any]) -> tuple[str, int | None, dict[str, Any]]:
        nav_error: Exception | None = None
        response = None
        try:
            response = page.goto(url, wait_until="domcontentloaded", timeout=int(self.wait_seconds * 1000))
        except Exception as exc:  # noqa: BLE001 - timeout, aborted request, etc.
            nav_error = exc
        if state["private_doc"]:
            raise UnsafeUrlError("The browser tried to open a local or private address; refused.")
        final_url = str(getattr(page, "url", "") or url)
        self._check_page_url(final_url)
        status = getattr(response, "status", None) if response is not None else None

        deadline = self.clock() + self.wait_seconds
        info: dict[str, Any] | None = None
        refusal = ""
        while True:
            info = self._read(page)
            if info is not None:
                refusal = self._refusal(info, status)
                title = str(info.get("title") or "").strip()
                text = str(info.get("text") or "").strip()
                ready = str(info.get("ready") or "")
                if not refusal and ready == "complete" and text:
                    return final_url, self._status(info, status), info
                if not refusal and self.clock() >= deadline and (title or text):
                    return final_url, self._status(info, status), info
            if self.clock() >= deadline:
                break
            self._pause(page, self.poll_seconds)
        if state["private_doc"]:
            raise UnsafeUrlError("The browser tried to open a local or private address; refused.")
        if refusal:
            raise BlockedError(refusal, url=url, status=status)
        if info is None or not (str(info.get("title") or "").strip() or str(info.get("text") or "").strip()):
            detail = f" {nav_error}" if nav_error else ""
            raise BlockedError(f"The page showed no readable content in Chrome after "
                               f"{self.wait_seconds:g}s.{detail}", url=url, status=status)
        raise BlockedError(f"The page didn't finish loading in Chrome after {self.wait_seconds:g}s.",
                           url=url, status=status)

    def _read(self, page: Any) -> dict[str, Any] | None:
        try:
            info = page.evaluate(READ_JS)
        except Exception:  # noqa: BLE001 - page navigating or closed
            return None
        return info if isinstance(info, dict) else None

    @staticmethod
    def _challenge(info: dict[str, Any]) -> str:
        reason = challenge_reason(str(info.get("title") or ""), str(info.get("text") or ""))
        if not reason and info.get("challenge"):
            reason = "bot check form is showing"
        return reason

    @staticmethod
    def _status(info: dict[str, Any], status: int | None) -> int | None:
        """The HTTP status of the page showing now, or of the first load if Chrome doesn't say."""
        return info.get("status") or status

    def _refusal(self, info: dict[str, Any], status: int | None) -> str:
        """Why the page showing now isn't the real content, or ''."""
        reason = self._challenge(info)
        if reason:
            return f"The site showed a bot check ({reason})."
        now = self._status(info, status)
        return f"The site answered {now}." if now in BLOCKED_STATUSES else ""

    def _browse(self, page: Any) -> None:
        """Read-only scrolling and expanding of posts/comments."""
        for _ in range(max(0, self.scroll_steps)):
            try:
                page.evaluate(SCROLL_JS)
            except Exception:  # noqa: BLE001
                break
            if self.settle_seconds:
                self._pause(page, self.settle_seconds)
        for _ in range(2):
            try:
                clicked = page.evaluate(EXPAND_JS)
            except Exception:  # noqa: BLE001
                clicked = 0
            if self.settle_seconds:
                self._pause(page, self.settle_seconds)
            for _ in range(max(1, self.scroll_steps // 2)):
                try:
                    page.evaluate(SCROLL_JS)
                except Exception:  # noqa: BLE001
                    break
                if self.settle_seconds:
                    self._pause(page, self.settle_seconds)
            if not clicked:
                break

    def _next_url(self, page: Any) -> str:
        try:
            href = page.evaluate(NEXT_JS)
        except Exception:  # noqa: BLE001
            return ""
        if not isinstance(href, str) or not href.strip():
            return ""
        base = str(getattr(page, "url", "") or "")
        try:
            full = urllib.parse.urljoin(base, href.strip())
        except ValueError:
            return ""
        parsed = urllib.parse.urlparse(full)
        if parsed.scheme not in ("http", "https"):
            return ""
        return urllib.parse.urldefrag(full)[0]
