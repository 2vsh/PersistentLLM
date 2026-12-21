import sys

import pytest

from persistentllm import browser as B
from persistentllm.browser import BrowserReader, BrowserUnavailableError
from persistentllm.fetch import BlockedError, FetchError, UnsafeUrlError


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def state(title="Thread", text="Visible post text " * 20, ready="complete", challenge=False):
    return {"title": title, "text": text, "ready": ready, "challenge": challenge}


class FakeRequest:
    def __init__(self, url, method="GET", resource_type="xhr"):
        self.url = url
        self.method = method
        self.resource_type = resource_type

    def is_navigation_request(self):
        return self.resource_type == "document"


class FakeRoute:
    def __init__(self, request):
        self.request = request
        self.action = None

    def continue_(self):
        self.action = "continue"

    def abort(self, reason=None):
        self.action = ("abort", reason)


class FakeResponse:
    def __init__(self, status):
        self.status = status


class FakePage:
    def __init__(self, context):
        self.context = context
        self.url = "about:blank"
        self.read_counts = {}
        self.evaluate_calls = []
        self.navigations = []

    def goto(self, url, wait_until=None, timeout=None):
        self.navigations.append((url, wait_until, timeout))
        return self.context.site.navigate(self, url, self.context.route_handler)

    def evaluate(self, script):
        self.evaluate_calls.append(script)
        return self.context.site.evaluate(self, script)


class FakeContext:
    def __init__(self, site):
        self.site = site
        self.route_pattern = None
        self.route_handler = None
        self.pages = [FakePage(self)]
        self.closed = False

    def route(self, pattern, handler):
        self.route_pattern = pattern
        self.route_handler = handler

    def new_page(self):
        page = FakePage(self)
        self.pages.append(page)
        return page

    def close(self):
        self.closed = True


class FakeChromium:
    def __init__(self, site):
        self.site = site

    def launch_persistent_context(self, **kwargs):
        self.site.launch_kwargs = kwargs
        self.site.context = FakeContext(self.site)
        return self.site.context


class FakePlaywright:
    def __init__(self, site):
        self.chromium = FakeChromium(site)
        self.stopped = False
        self.site = site

    def stop(self):
        self.stopped = True


class FakeSite:
    """A pretend browser: pages are states returned by evaluate(READ_JS)."""

    def __init__(self, pages=None, redirects=None, subrequests=None):
        self.pages = pages or {}
        self.redirects = redirects or {}
        self.subrequests = subrequests or {}
        self.scrolls = {}
        self.expands = {}
        self.goto_calls = []
        self.guard_actions = []
        self.launch_kwargs = None
        self.context = None
        self.instances = []

    def factory(self):
        self.instances.append(FakePlaywright(self))
        return self.instances[-1]

    def navigate(self, page, url, handler):
        self.goto_calls.append(url)
        targets = [url]
        if url in self.redirects:
            targets.append(self.redirects[url])
        final = targets[-1]
        for target in targets:
            req = FakeRequest(target, "GET", "document")
            route = FakeRoute(req)
            if handler:
                handler(route)
            self.guard_actions.append((req, route.action))
            if isinstance(route.action, tuple) and route.action[0] == "abort":
                raise RuntimeError(f"net::ERR_BLOCKED_BY_CLIENT {target}")
        for req in self.subrequests.get(final, []):
            route = FakeRoute(req)
            if handler:
                handler(route)
            self.guard_actions.append((req, route.action))
        page.url = final
        spec = self.pages.get(final, {})
        return FakeResponse(spec.get("status", 200))

    def evaluate(self, page, script):
        spec = self.pages.get(page.url, {})
        if script.startswith("/*pllm:read*/"):
            states = spec.get("states") or [{"title": "", "text": "", "ready": "complete"}]
            index = page.read_counts.get(page.url, 0)
            page.read_counts[page.url] = index + 1
            return states[min(index, len(states) - 1)]
        if script.startswith("/*pllm:scroll*/"):
            self.scrolls[page.url] = self.scrolls.get(page.url, 0) + 1
            return True
        if script.startswith("/*pllm:expand*/"):
            clicks = self.expands.get(page.url)
            if isinstance(clicks, list):
                return clicks.pop(0) if clicks else 0
            return clicks or 0
        if script.startswith("/*pllm:next*/"):
            return spec.get("next", "")
        return None


def public_resolver(host):
    if host in ("127.0.0.1", "192.168.1.5", "::1") or host.startswith("10."):
        return ["10.0.0.1"]
    return ["93.184.216.34"]


def reader(site, clock=None, **kwargs):
    clock = clock or FakeClock()
    defaults = dict(resolve=public_resolver, wait_seconds=20.0, poll_seconds=0.5,
                    site_pause=1.5, settle_seconds=0.0, sleep=clock.sleep, clock=clock,
                    playwright_factory=site.factory)
    defaults.update(kwargs)
    return BrowserReader(**defaults)


def test_browser_waits_for_challenge_to_clear_and_returns_real_text(isolated_home):
    url = "https://www.mustang7g.com/threads/whipple.123/"
    site = FakeSite({url: {"states": [
        state("Just a moment...", "Checking your browser before accessing mustang7g.com."),
        state("Just a moment...", "Checking your browser before accessing mustang7g.com."),
        state("Whipple on Dark Horse bumper", "Post: the heat exchanger clears the bumper. " * 10),
    ]}})
    clock = FakeClock()
    r = reader(site, clock=clock)
    page = r.get(url)

    assert page.via == "browser" and page.kind == "html"
    assert page.title == "Whipple on Dark Horse bumper"
    assert "heat exchanger clears the bumper" in page.text
    assert "Just a moment" not in page.text and "Checking your browser" not in page.text
    assert clock.t >= 1.0  # waited through two polls
    # visible Chrome with its own profile inside the data folder
    kwargs = site.launch_kwargs
    assert kwargs["channel"] == "chrome" and kwargs["headless"] is False
    assert kwargs["service_workers"] == "block"
    profile = isolated_home.resolve() / "browser-profile"
    assert kwargs["user_data_dir"] == str(profile)
    assert site.instances[0].stopped and site.context.closed


def test_browser_challenge_still_showing_is_blocked_never_returned():
    url = "https://www.reddit.com/r/s650Mustang/comments/abc/thread/"
    site = FakeSite({url: {"states": [state("Prove your humanity", "Prove your humanity")]}})
    clock = FakeClock()
    r = reader(site, clock=clock, wait_seconds=2.0, poll_seconds=0.5)
    with pytest.raises(BlockedError) as info:
        r.get(url)
    assert "bot check" in info.value.reason and "Prove your humanity" in info.value.reason
    assert clock.t >= 2.0
    assert site.instances[0].stopped and site.context.closed


def test_browser_dom_challenge_element_is_blocked():
    url = "https://mustang7g.com/threads/x.1/"
    site = FakeSite({url: {"states": [state("Forum", "Real looking words here", challenge=True)]}})
    r = reader(site, wait_seconds=0.5, poll_seconds=0.25)
    with pytest.raises(BlockedError, match="bot check"):
        r.get(url)


def test_browser_blocks_private_requests_and_non_get_requests():
    url = "https://mustang7g.com/threads/x.1/"
    site = FakeSite(
        {url: {"states": [state("Thread", "Healthy page text " * 10)]}},
        subrequests={url: [
            FakeRequest("https://cdn.example.com/app.js", "GET"),
            FakeRequest("http://127.0.0.1:8080/secret", "GET"),
            FakeRequest("http://192.168.1.5/router", "GET"),
            FakeRequest("http://[::1]:8000/secret", "GET"),
            FakeRequest("https://mustang7g.com/posts", "POST"),
            FakeRequest("https://mustang7g.com/posts", "DELETE"),
        ]},
    )
    page = reader(site).get(url)
    assert "Healthy page text" in page.text
    actions = {req.url + " " + req.method: action for req, action in site.guard_actions}
    assert actions["https://cdn.example.com/app.js GET"] == "continue"
    assert actions["http://127.0.0.1:8080/secret GET"][0] == "abort"
    assert actions["http://192.168.1.5/router GET"][0] == "abort"
    assert actions["http://[::1]:8000/secret GET"][0] == "abort"
    assert actions["https://mustang7g.com/posts POST"][0] == "abort"
    assert actions["https://mustang7g.com/posts DELETE"][0] == "abort"
    assert site.launch_kwargs["accept_downloads"] is False


def test_browser_refuses_redirect_to_private_address():
    url = "https://mustang7g.com/threads/x.1/"
    site = FakeSite({url: {"states": [state("Thread", "text " * 100)]}},
                    redirects={url: "http://127.0.0.1/admin"})
    with pytest.raises(UnsafeUrlError, match="private"):
        reader(site).get(url)
    assert site.instances[0].stopped


def test_browser_refuses_private_start_url_before_launching():
    site = FakeSite()
    with pytest.raises(UnsafeUrlError):
        reader(site).get("http://127.0.0.1:8000/")
    assert site.instances == []


def test_browser_pauses_between_pages_on_same_site():
    site = FakeSite({
        "https://steeda.com/a": {"states": [state("A", "page a text " * 10)]},
        "https://steeda.com/b": {"states": [state("B", "page b text " * 10)]},
        "https://lmr.com/c": {"states": [state("C", "page c text " * 10)]},
    })
    clock = FakeClock()
    sleeps = []
    r = reader(site, clock=clock, sleep=lambda s: (sleeps.append(s), clock.sleep(s)))
    r.get("https://steeda.com/a")
    r.get("https://steeda.com/b")
    assert any(abs(s - 1.5) < 0.001 for s in sleeps)
    after_same_site = clock.t
    assert after_same_site >= 1.5
    r.get("https://lmr.com/c")
    assert clock.t == after_same_site  # a different site doesn't wait


def test_browser_scrolls_expands_and_follows_next_page():
    page1 = "https://www.mustang7g.com/threads/whipple.123/"
    page2 = "https://www.mustang7g.com/threads/whipple.123/page-2"
    site = FakeSite({
        page1: {"states": [state("Whipple thread", "First page post " * 10)],
                "next": "/threads/whipple.123/page-2"},
        page2: {"states": [state("Whipple thread page 2", "Second page post " * 10)],
                "next": page1},
    })
    site.expands[page1] = [2, 0]
    page = reader(site).get(page1)
    assert "First page post" in page.text and "[page 2]" in page.text and "Second page post" in page.text
    assert site.goto_calls == [page1, page2]  # stops when the next link loops back
    assert site.scrolls.get(page1, 0) > 0
    assert site.expands[page1] == []  # clicked "show more" buttons twice (2 then 0)


def test_browser_profile_must_be_its_own_folder_in_the_data_folder(tmp_path, isolated_home):
    inside = isolated_home / "my-profile"
    r = BrowserReader(profile_dir=inside, playwright_factory=lambda: None)
    assert r.profile_dir == inside
    with pytest.raises(ValueError):
        BrowserReader(profile_dir=tmp_path / "outside")
    with pytest.raises(ValueError):
        BrowserReader(profile_dir=isolated_home)


def test_browser_missing_playwright_explains_the_extra(monkeypatch, isolated_home):
    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    r = BrowserReader(resolve=public_resolver, site_pause=0)
    with pytest.raises(BrowserUnavailableError, match="Playwright"):
        r.get("https://mustang7g.com/threads/x.1/")


def test_browser_empty_or_stuck_page_is_blocked():
    url = "https://steeda.com/x"
    site = FakeSite({url: {"states": [state("", "", ready="loading")]}})
    with pytest.raises(BlockedError, match="no readable content"):
        reader(site, wait_seconds=1.0, poll_seconds=0.5).get(url)


def test_403_check_page_that_reloads_into_the_real_page_is_read():
    url = "https://www.mustang7g.com/threads/whipple.123/"
    site = FakeSite({url: {"status": 403, "states": [
        {**state("Just a moment...", "one moment"), "status": 403},
        {**state("Loading", "short"), "status": 403},
        {**state("Real thread"), "status": 200}]}})
    assert reader(site).get(url).title == "Real thread"


def test_403_that_never_clears_is_blocked_after_the_full_wait():
    url = "https://lmr.com/item/x"
    site = FakeSite({url: {"status": 403, "states": [{**state("lmr.com", "Refused"), "status": 403}]}})
    clock = FakeClock()
    with pytest.raises(BlockedError, match="403"):
        reader(site, clock=clock).get(url)
    assert clock.t >= 20


def test_waiting_lets_the_page_keep_loading():
    waits = []

    class Page:
        def wait_for_timeout(self, ms):
            waits.append(ms)
    BrowserReader(resolve=public_resolver)._pause(Page(), 0.5)
    assert waits == [500]
