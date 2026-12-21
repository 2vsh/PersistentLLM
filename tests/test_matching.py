from persistentllm.matching import canonical_url, loose_url_match, urls_match


def test_canonical_url_removes_small_differences():
    a = "https://www.Mustang7G.com/threads/whipple-fit.123/?utm_source=news&b=2&a=1#post-5"
    b = "http://mustang7g.com/threads/whipple-fit.123?a=1&b=2&fbclid=abc"
    assert canonical_url(a) == canonical_url(b) == "mustang7g.com/threads/whipple-fit.123?a=1&b=2"
    assert urls_match(a, b)
    assert canonical_url("https://example.com/") == canonical_url("http://www.example.com")
    assert canonical_url("https://example.com/Path") != canonical_url("https://example.com/path")
    assert canonical_url("https://example.com/a?page=2") != canonical_url("https://example.com/a?page=3")
    assert canonical_url("https://example.com:8443/a") == "example.com:8443/a"
    assert canonical_url("https://example.com:443/a") == "example.com/a"
    assert canonical_url("ftp://example.com/a") == "ftp://example.com/a"


def test_loose_match_handles_redirect_path_segment():
    assert urls_match("https://mustang7g.com/threads/x.1/post-1", "https://www.mustang7g.com/threads/x.1/")
    assert loose_url_match("https://mustang7g.com/threads/x.1/post-1", "https://mustang7g.com/threads/x.1")
    # other pages of the same thread, or other sites, don't match
    assert not urls_match("https://mustang7g.com/threads/x.1/page-2", "https://mustang7g.com/threads/x.1/")
    assert not urls_match("https://mustang7g.com/threads/x.1/", "https://mustang7g.com/threads/x.2/")
    assert not urls_match("https://a.com/x", "https://b.com/x")
    assert not urls_match("https://example.com/", "https://example.com/anything")
    assert not urls_match("https://example.com/a?page=2", "https://example.com/a?page=3")
    assert not urls_match("https://example.com/a?x=1", "https://example.com/a")
