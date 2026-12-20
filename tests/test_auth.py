import base64
import hashlib
import threading
import time
import urllib.parse
import urllib.request

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa

from persistentllm import auth, storage
from persistentllm.errors import NotSignedIn, SignInRequired


def test_pkce_challenge_matches_verifier():
    verifier, challenge = auth.make_pkce()
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    assert challenge == expected
    assert "=" not in challenge and 43 <= len(verifier) <= 128


def test_authorize_url_first_registration():
    url = auth.build_authorize_url(client_id=auth.DYNAMIC_CLIENT_ID, host_id="h1",
                                   redirect_uri="http://127.0.0.1:1455/auth/callback",
                                   state="s", nonce="n", code_challenge="c")
    parsed = urllib.parse.urlparse(url)
    q = dict(urllib.parse.parse_qsl(parsed.query))
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == auth.AUTHORIZE_URL
    assert q["client_id"] == "dynamic_agent_client"
    assert q["agent_name_hint"] == "PersistentLLM"
    assert q["scope"].split() == auth.SCOPES
    assert "chatgpt.tokens.use.direct" in q["scope"]
    assert q["resource"] == "https://api.openai.com/v1"
    assert q["code_challenge_method"] == "S256"
    assert q["ext_agent_host_id"] == "h1"
    assert "%20" in url  # spaces encoded, not '+'


def test_authorize_url_reauth_omits_name_hint():
    url = auth.build_authorize_url(client_id="oaiapp_123", host_id="h1",
                                   redirect_uri="http://127.0.0.1:1455/auth/callback",
                                   state="s", nonce="n", code_challenge="c", id_token_hint="tok")
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
    assert "agent_name_hint" not in q
    assert q["id_token_hint"] == "tok"


def test_host_id_is_stable_uuid_urn():
    value = storage.host_id()
    assert value == storage.host_id()
    assert value.startswith("urn:uuid:") and len(value) == len("urn:uuid:") + 36


def test_host_id_replaces_old_format():
    storage.write_private_json(storage.app_dir() / "host.json", {"ext_agent_host_id": "persistentllm-abc"})
    assert storage.host_id().startswith("urn:uuid:")


def test_credentials_roundtrip_keeps_newest_refresh_token():
    old = auth.Credentials(client_id="oaiapp_1", access_token="a1", refresh_token="r1",
                           scopes=["chatgpt.tokens.use.direct"], email="me@example.com")
    new = auth.credentials_from_token_response("oaiapp_1", {"access_token": "a2", "refresh_token": "r2",
                                                            "expires_in": 3600}, previous=old, now=1000)
    assert new.refresh_token == "r2" and new.expires_at == 4600
    assert new.has_plan_scope and new.email == "me@example.com"
    auth.save_credentials(new)
    assert auth.load_credentials() == new


def _token_transport(responses):
    calls = []

    def handler(request):
        calls.append(dict(urllib.parse.parse_qsl(request.content.decode())))
        status, body = responses.pop(0)
        return httpx.Response(status, json=body)

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_refresh_rotates_and_saves():
    auth.save_credentials(auth.Credentials(client_id="oaiapp_1", access_token="a1", refresh_token="r1",
                                           expires_at=0, scopes=["chatgpt.tokens.use.direct"]))
    http, calls = _token_transport([(200, {"access_token": "a2", "refresh_token": "r2", "expires_in": 3600})])
    creds = auth.get_valid_credentials(http)
    assert creds.access_token == "a2"
    assert calls[0] == {"grant_type": "refresh_token", "client_id": "oaiapp_1",
                        "refresh_token": "r1", "resource": auth.RESOURCE}
    assert auth.load_credentials().refresh_token == "r2"


def test_dead_refresh_clears_tokens_but_keeps_client_id():
    auth.save_credentials(auth.Credentials(client_id="oaiapp_1", access_token="a1", refresh_token="r1"))
    http, _ = _token_transport([(400, {"error": "refresh_token_reused"})])
    with pytest.raises(SignInRequired):
        auth.get_valid_credentials(http)
    saved = auth.load_credentials()
    assert saved.client_id == "oaiapp_1" and not saved.refresh_token


def test_not_signed_in():
    with pytest.raises(NotSignedIn):
        auth.get_valid_credentials(httpx.Client())


def test_fresh_token_skips_refresh():
    auth.save_credentials(auth.Credentials(client_id="c", access_token="a", refresh_token="r",
                                           expires_at=time.time() + 3600))
    http, calls = _token_transport([])
    assert auth.get_valid_credentials(http).access_token == "a"
    assert calls == []


class _FakeJWKS:
    def __init__(self, public_key):
        self.public_key = public_key

    def get_signing_key_from_jwt(self, _token):
        return type("K", (), {"key": self.public_key})()


def _id_token(key, **claims):
    base = {"iss": auth.ISSUER, "aud": "oaiapp_1", "exp": int(time.time()) + 600,
            "nonce": "n1", "email": "me@example.com"}
    base.update(claims)
    return jwt.encode(base, key, algorithm="RS256")


def test_verify_id_token():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwks = _FakeJWKS(key.public_key())
    claims = auth.verify_id_token(_id_token(key), client_id="oaiapp_1", nonce="n1", jwks_client=jwks)
    assert claims["email"] == "me@example.com"
    with pytest.raises(Exception):
        auth.verify_id_token(_id_token(key, nonce="other"), client_id="oaiapp_1", nonce="n1", jwks_client=jwks)
    with pytest.raises(jwt.InvalidAudienceError):
        auth.verify_id_token(_id_token(key, aud="someone_else"), client_id="oaiapp_1", nonce="n1",
                             jwks_client=jwks)


def test_full_login_flow(monkeypatch):
    """Simulate the browser: open the authorize URL, then hit our loopback callback."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    captured = {}
    real_verify = auth.verify_id_token

    def fake_verify(id_token, *, client_id, nonce, jwks_client=None):
        captured["nonce"] = nonce
        return real_verify(id_token, client_id=client_id, nonce=nonce,
                           jwks_client=_FakeJWKS(key.public_key()))

    monkeypatch.setattr(auth, "verify_id_token", fake_verify)

    def browser(url):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        captured["authorize"] = q

        def hit():
            cb = q["redirect_uri"] + "?" + urllib.parse.urlencode(
                {"code": "code1", "state": q["state"], "client_id": "oaiapp_1",
                 "scope": " ".join(auth.SCOPES)})
            urllib.request.urlopen(cb).read()

        threading.Thread(target=hit).start()

    def token_handler(request):
        form = dict(urllib.parse.parse_qsl(request.content.decode()))
        captured["token_form"] = form
        return httpx.Response(200, json={
            "access_token": "a1", "refresh_token": "r1", "token_type": "Bearer", "expires_in": 3600,
            "scope": " ".join(auth.SCOPES),
            "id_token": _id_token(key, nonce=captured["authorize"]["nonce"]),
        })

    http = httpx.Client(transport=httpx.MockTransport(token_handler))
    creds = auth.login(open_browser=browser, timeout=10, http=http, print_fn=lambda *_: None)

    assert creds.client_id == "oaiapp_1" and creds.email == "me@example.com" and creds.has_plan_scope
    form = captured["token_form"]
    assert form["grant_type"] == "authorization_code" and form["client_id"] == "oaiapp_1"
    assert form["redirect_uri"] == captured["authorize"]["redirect_uri"]
    challenge = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).rstrip(b"=").decode()
    assert challenge == captured["authorize"]["code_challenge"]
    assert auth.load_credentials().refresh_token == "r1"
