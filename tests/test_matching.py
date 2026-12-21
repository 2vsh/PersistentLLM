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


def test_only_a_post_redirect_matches_loosely():
    thread, post = "https://www.mustang7g.com/threads/x.1/", "https://mustang7g.com/threads/x.1/post-1"
    assert loose_url_match(post, thread)
    # One way only: the thread is not the post, and asking for a post is not asking for the thread.
    assert not loose_url_match(thread, post) and not urls_match(post, thread)
    for a, b in [("https://mustang7g.com/threads/x.1/page-2", thread),
                 ("https://mustang7g.com/threads/x.2/", thread),
                 ("https://lmr.com/products/bumper", "https://lmr.com/products"),
                 ("https://mustang7g.com/forums/threads/x.1/", "https://mustang7g.com/forums"),
                 ("https://a.com/x", "https://b.com/x"),
                 ("https://example.com/anything", "https://example.com/"),
                 ("https://example.com/a?page=2", "https://example.com/a?page=3"),
                 ("https://example.com/a?x=1", "https://example.com/a")]:
        assert not urls_match(a, b) and not loose_url_match(a, b), (a, b)


def test_reddit_thread_title_is_optional_but_comments_and_subreddits_differ():
    base = "https://www.reddit.com/r/Mustang"
    assert urls_match(f"{base}/comments/1i18toe/", f"{base}/comments/1i18toe/front_bumper_swap/")
    assert not urls_match(f"{base}/comments/1i18toe/", f"{base}/comments/1i18toe/front_bumper_swap/m123/")
    assert not urls_match(base, f"{base}/comments/1i18toe/front_bumper_swap/")
