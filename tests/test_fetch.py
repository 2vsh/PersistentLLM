import json

import httpx
import pytest

from persistentllm.fetch import (BlockedError, FetchError, Fetcher, Page, UnsafeUrlError, challenge_reason,
                                 check_public_url, find_passages, html_to_text, parse_pages, render)


def public(_host):
    return ["93.184.216.34"]


def make_pdf(pages):
    """A minimal valid PDF with one line of text per page."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None,
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        content_id = len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out = b"%PDF-1.4\n"
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


def fetcher(handler):
    return Fetcher(http=httpx.Client(transport=httpx.MockTransport(handler)), resolve=public)


def test_html_to_text_drops_scripts_and_keeps_title():
    title, text = html_to_text("<html><head><title>Kit</title><script>x=1</script></head>"
                               "<body><nav>menu</nav><h1>Bumper</h1><p>Fits 2024&ndash;2026 GT</p>"
                               "<table><tr><td>A</td><td>B</td></tr></table></body></html>")
    assert title == "Kit"
    assert "Bumper" in text and "Fits 2024–2026 GT" in text and "x=1" not in text and "menu" not in text
    assert "A | B" in text


def test_private_addresses_refused():
    for addr in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.169.254", "::1"):
        with pytest.raises(FetchError):
            check_public_url("http://example.com/", resolve=lambda _h, a=addr: [a])
    with pytest.raises(FetchError):
        check_public_url("file:///etc/passwd", resolve=public)
    assert check_public_url("https://example.com/x", resolve=public) == "https://example.com/x"


def test_redirect_to_private_address_refused():
    def handler(request):
        if request.url.host == "example.com":
            return httpx.Response(302, headers={"location": "http://internal.local/"})
        return httpx.Response(200, text="secret")

    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(handler)),
                resolve=lambda h: ["10.0.0.1"] if h == "internal.local" else ["93.184.216.34"])
    with pytest.raises(FetchError, match="private"):
        f.get("https://example.com/")


def test_fetch_html_and_render_slices():
    body = "<title>T</title><p>" + "word " * 5000 + "</p>"
    page = fetcher(lambda r: httpx.Response(200, text=body, headers={"content-type": "text/html"})).get(
        "https://example.com/a")
    out = render(page, max_chars=1000)
    assert "Title: T" in out and "more characters" in out and "start=1000" in out


def test_fetch_pdf_pages_and_page_fragment():
    pdf = make_pdf([f"Page {i} text Whipple" if i == 3 else f"Page {i} text" for i in range(1, 8)])
    f = fetcher(lambda r: httpx.Response(200, content=pdf, headers={"content-type": "application/pdf"}))
    page = f.get("https://example.com/manual.pdf#page=3")
    assert page.kind == "pdf" and "(PDF, 7 pages)" in page.text
    assert "[page 2]" in page.text and "[page 6]" in page.text and "[page 7]" not in page.text
    assert "Whipple" in page.text
    assert "[page 7]" in f.get("https://example.com/manual.pdf", pages="7").text


def test_parse_pages():
    assert parse_pages("2-4,9", 10) == [2, 3, 4, 9]
    assert parse_pages("50-60", 10) == list(range(1, 11))
    assert parse_pages(None, 3) == [1, 2, 3]


def test_reddit_thread_uses_json():
    data = [{"data": {"children": [{"data": {"title": "Dark Horse bumper on GT", "subreddit": "s650Mustang",
                                              "author": "op", "score": 10, "selftext": "Installed it",
                                              "permalink": "/r/x"}}]}},
            {"data": {"children": [{"kind": "t1", "data": {"author": "a", "score": 3, "body": "Whipple fits?",
                                                           "replies": {"data": {"children": [
                                                               {"kind": "t1", "data": {"author": "op", "score": 2,
                                                                                       "body": "Yes, trimmed duct",
                                                                                       "replies": ""}}]}}}}]}}]
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json=data)

    page = fetcher(handler).get("https://www.reddit.com/r/s650Mustang/comments/abc/dark_horse_bumper/")
    assert seen["url"].startswith("https://www.reddit.com/r/s650Mustang/comments/abc/dark_horse_bumper.json")
    assert page.kind == "reddit" and "Whipple fits?" in page.text and "  - u/op (2): Yes, trimmed duct" in page.text


def test_http_errors_become_fetch_errors():
    with pytest.raises(FetchError, match="403"):
        fetcher(lambda r: httpx.Response(403)).get("https://example.com/")


def test_find_passages_ranks_matches():
    text = ("filler " * 300) + "The heat exchanger clears the Dark Horse bumper." + (" filler" * 300)
    out = find_passages(text, "heat exchanger bumper", 2000)
    assert "heat exchanger clears" in out and len(out) < 1000
    assert "none of these words" in find_passages("abc", "zzzz", 100)


# ------------------------------------------------------------------ browser fallback

class FakeBrowser:
    def __init__(self, page=None, error=None):
        self.calls = []
        self.page = page
        self.error = error

    def get(self, url):
        self.calls.append(url)
        if self.error:
            raise self.error
        return self.page


CHALLENGE_HTML = ("<html><head><title>Just a moment...</title></head><body>"
                  "<p>Checking your browser before accessing example.com.</p></body></html>")


def test_403_falls_back_to_visible_browser_and_is_cached():
    fake = FakeBrowser(page=Page(url="https://mustang7g.com/t/1", title="Forum thread", kind="html",
                                 text="Real forum post about the Whipple bumper", via="browser"))
    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403))),
                resolve=public, browser=fake)
    page = f.get("https://mustang7g.com/t/1")
    assert page.via == "browser" and "Real forum post" in page.text
    assert fake.calls == ["https://mustang7g.com/t/1"]
    f.get("https://mustang7g.com/t/1")
    assert fake.calls == ["https://mustang7g.com/t/1"]  # cached, browser not opened again


def test_challenge_page_with_200_is_not_saved_as_content_and_falls_back():
    fake = FakeBrowser(error=BlockedError('The site showed a bot check (title "Just a moment...").',
                                          url="https://lmr.com/x", status=200))
    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, text=CHALLENGE_HTML, headers={"content-type": "text/html"}))),
        resolve=public, browser=fake)
    with pytest.raises(BlockedError) as info:
        f.get("https://lmr.com/x")
    assert "Just a moment" in info.value.reason and "In visible Chrome" in info.value.reason
    assert info.value.status == 200 and fake.calls == ["https://lmr.com/x"]


def test_challenge_page_with_200_is_read_when_browser_succeeds():
    fake = FakeBrowser(page=Page(url="https://lmr.com/x", title="LMR bumper", kind="html",
                                 text="Bumper fits 2024+ GT", via="browser"))
    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, text=CHALLENGE_HTML, headers={"content-type": "text/html"}))),
        resolve=public, browser=fake)
    page = f.get("https://lmr.com/x")
    assert page.via == "browser" and "Bumper fits" in page.text
    assert "Just a moment" not in page.text and "Checking your browser" not in page.text


def test_reddit_403_opens_original_thread_url_in_browser_not_json():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(403)

    fake = FakeBrowser(page=Page(url="https://www.reddit.com/r/x/comments/abc/t/", title="Thread",
                                 kind="html", text="comments", via="browser"))
    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(handler)), resolve=public, browser=fake)
    thread = "https://www.reddit.com/r/x/comments/abc/t/"
    page = f.get(thread)
    assert ".json?" in seen[0] and fake.calls == [thread] and page.via == "browser"


def test_browser_unavailable_or_off_is_a_blocked_error():
    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403))),
                resolve=public, browser=False)
    with pytest.raises(BlockedError, match="Browser fallback is off"):
        f.get("https://example.com/")
    fake = FakeBrowser(error=FetchError('Playwright isn\'t installed. Install the optional extra'))
    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403))),
                resolve=public, browser=fake)
    with pytest.raises(BlockedError, match="isn't installed"):
        f.get("https://example.com/")


def test_browser_safety_error_is_not_treated_as_a_blocked_page():
    fake = FakeBrowser(error=UnsafeUrlError("127.0.0.1 is a local or private address"))
    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403))),
                resolve=public, browser=fake)
    with pytest.raises(UnsafeUrlError):
        f.get("https://example.com/")


def test_404_stays_a_plain_fetch_error_and_does_not_open_browser():
    fake = FakeBrowser(page=Page(url="https://example.com/", title="", kind="html", text="x"))
    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))),
                resolve=public, browser=fake)
    with pytest.raises(FetchError) as info:
        f.get("https://example.com/")
    assert not isinstance(info.value, BlockedError) and fake.calls == []


def test_normal_page_uses_fast_reader_only():
    fake = FakeBrowser()
    f = Fetcher(http=httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, text="<title>Ok</title><p>Hello</p>",
                                 headers={"content-type": "text/html"}))),
        resolve=public, browser=fake)
    page = f.get("https://example.com/")
    assert page.via == "fast" and fake.calls == []


def test_challenge_reason_ignores_long_articles_mentioning_human_checks():
    text = "In the forum, people ask how to verify you are human with Cloudflare. " * 200
    assert challenge_reason("Whipple thread", text) == ""
    assert "Just a moment" in challenge_reason("Just a moment...", "small")
    assert "Prove your humanity" in challenge_reason("Prove your humanity", "Please wait")
    assert challenge_reason("Title", "small", '<div id="challenge-running"></div>')


def test_challenge_reason_ignores_ordinary_pages_using_the_same_words():
    for title in ("Best captcha tips", "Fixing access denied errors on SYNC 4", "Airport security check wait times"):
        assert challenge_reason(title, "A short post.") == "", title
    # Cloudflare adds this script to ordinary pages too.
    assert challenge_reason("Grille", "Real content. " * 200, "<script src='/cdn-cgi/challenge-platform/x.js'>") == ""
    for title in ("Access Denied", "Attention Required! | Cloudflare", "Reddit - Prove your humanity"):
        assert challenge_reason(title, "Blocked."), title
