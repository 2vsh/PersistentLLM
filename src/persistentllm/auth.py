"""Sign in with ChatGPT for a local, open-source app.

Implements OpenAI's documented flow for using a person's ChatGPT plan in a
locally hosted app (developers.openai.com/siwc/token-sharing-open-source):

  1. OAuth authorization code + PKCE at auth.openai.com, with a loopback
     redirect on 127.0.0.1. The first sign-in registers this app dynamically
     (client_id=dynamic_agent_client) and OpenAI returns a real client_id,
     which is saved and reused.
  2. The plan-usage scope `chatgpt.tokens.use.direct` must be granted; the
     person can decline it on the consent screen.
  3. Access tokens last about an hour; refresh tokens last 30 days and rotate
     on every refresh, so refreshes are serialized and the newest is saved.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import os
import secrets
import threading
import time
import urllib.parse
import webbrowser
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
import jwt

from . import storage
from .errors import NotSignedIn, PersistentLLMError, SignInRequired

ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
OPENID_CONFIG_URL = f"{ISSUER}/.well-known/openid-configuration"
RESOURCE = "https://api.openai.com/v1"
DYNAMIC_CLIENT_ID = "dynamic_agent_client"
AGENT_NAME = "PersistentLLM"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = ["openid", "profile", "email", "offline_access", "resource.invoke", PLAN_SCOPE]
CALLBACK_PATH = "/auth/callback"
DEFAULT_PORTS = (1455, 1456, 1457, 1458, 1459)

# Refresh-token errors that mean the token set is dead and the person must sign in again.
DEAD_REFRESH_ERRORS = {
    "invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
    "refresh_token_invalidated", "refresh_token_reused",
}

REFRESH_MARGIN_SECONDS = 120


# --------------------------------------------------------------------------- credentials

@dataclass
class Credentials:
    client_id: str
    access_token: str = ""
    refresh_token: str = ""
    id_token: str = ""
    expires_at: float = 0.0
    scopes: list[str] = field(default_factory=list)
    email: str = ""

    @property
    def signed_in(self) -> bool:
        return bool(self.access_token and self.refresh_token)

    @property
    def has_plan_scope(self) -> bool:
        return PLAN_SCOPE in self.scopes

    def needs_refresh(self, now: float | None = None) -> bool:
        return (now or time.time()) >= self.expires_at - REFRESH_MARGIN_SECONDS

    def cleared(self) -> "Credentials":
        """Drop tokens but keep the issued client_id so re-sign-in reuses the registration."""
        return Credentials(client_id=self.client_id, id_token=self.id_token, email=self.email)


def credentials_path() -> Path:
    return storage.app_dir() / "credentials.json"


def load_credentials() -> Credentials | None:
    data = storage.read_json(credentials_path())
    if not data or not data.get("client_id"):
        return None
    known = {k: data[k] for k in Credentials.__dataclass_fields__ if k in data}
    return Credentials(**known)


def save_credentials(creds: Credentials) -> None:
    storage.write_private_json(credentials_path(), asdict(creds))


def parse_scopes(token_response: dict[str, Any]) -> list[str]:
    raw = token_response.get("scope", token_response.get("scopes", ""))
    if isinstance(raw, list):
        return [str(s) for s in raw]
    return [s for s in str(raw).split() if s]


def credentials_from_token_response(client_id: str, resp: dict[str, Any],
                                    previous: Credentials | None = None,
                                    now: float | None = None) -> Credentials:
    now = now or time.time()
    scopes = parse_scopes(resp) or (previous.scopes if previous else [])
    return Credentials(
        client_id=client_id,
        access_token=resp["access_token"],
        # Refresh tokens rotate: always keep the newest one we were given.
        refresh_token=resp.get("refresh_token") or (previous.refresh_token if previous else ""),
        id_token=resp.get("id_token") or (previous.id_token if previous else ""),
        expires_at=now + float(resp.get("expires_in", 3600)),
        scopes=scopes,
        email=previous.email if previous else "",
    )


# --------------------------------------------------------------------------- PKCE + URL

def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def make_pkce() -> tuple[str, str]:
    """Return (code_verifier, code_challenge) using S256."""
    verifier = b64url(secrets.token_bytes(48))
    challenge = b64url(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def build_authorize_url(*, client_id: str, host_id: str, redirect_uri: str, state: str,
                        nonce: str, code_challenge: str, id_token_hint: str | None = None,
                        login_hint: str | None = None) -> str:
    params: dict[str, str] = {
        "client_id": client_id,
        "ext_agent_host_id": host_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": " ".join(SCOPES),
        "resource": RESOURCE,
        "state": state,
        "nonce": nonce,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    if client_id == DYNAMIC_CLIENT_ID:
        params["agent_name_hint"] = AGENT_NAME  # only on first registration
    if id_token_hint:
        params["id_token_hint"] = id_token_hint
    if login_hint:
        params["login_hint"] = login_hint
    return f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params, quote_via=urllib.parse.quote)}"


# --------------------------------------------------------------------------- loopback server

_DONE_PAGE = b"""<!doctype html><meta charset="utf-8"><title>PersistentLLM</title>
<body style="font-family:system-ui;margin:3em"><h2>%s</h2><p>You can close this tab. Check the
PersistentLLM window to see whether sign-in finished.</p></body>"""


class _CallbackHandler(http.server.BaseHTTPRequestHandler):
    server: "_CallbackServer"

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != CALLBACK_PATH:
            self.send_response(404)
            self.end_headers()
            return
        params = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
        ok = "code" in params and "error" not in params
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(_DONE_PAGE % (b"Authorization received." if ok else b"Sign-in did not finish."))
        self.server.result = params
        self.server.done.set()

    def log_message(self, *_args: Any) -> None:  # keep codes out of the console
        return


class _CallbackServer(http.server.HTTPServer):
    # Never share the port with another sign-in still waiting (on Windows,
    # SO_REUSEADDR lets two processes bind 1455 and the wrong one gets the code).
    allow_reuse_address = False

    def server_bind(self) -> None:
        import socket
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, port: int):
        super().__init__(("127.0.0.1", port), _CallbackHandler)
        self.result: dict[str, str] | None = None
        self.done = threading.Event()


def start_callback_server(ports: tuple[int, ...] = DEFAULT_PORTS) -> _CallbackServer:
    last: OSError | None = None
    for port in ports:
        try:
            server = _CallbackServer(port)
        except OSError as exc:
            last = exc
            continue
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server
    raise PersistentLLMError(f"Could not open a local port for sign-in ({ports}): {last}")


# --------------------------------------------------------------------------- ID token

def verify_id_token(id_token: str, *, client_id: str, nonce: str,
                    jwks_client: Any | None = None) -> dict[str, Any]:
    """Check the ID token's signature, issuer, audience and nonce. Returns its claims."""
    if jwks_client is None:
        config = httpx.get(OPENID_CONFIG_URL, timeout=20).raise_for_status().json()
        jwks_client = jwt.PyJWKClient(config["jwks_uri"])
    key = jwks_client.get_signing_key_from_jwt(id_token).key
    claims = jwt.decode(id_token, key, algorithms=["RS256", "ES256"], audience=client_id,
                        issuer=ISSUER, options={"require": ["exp", "iss", "aud"]})
    if claims.get("nonce") != nonce:
        raise PersistentLLMError("Sign-in failed: the ID token's nonce did not match.")
    return claims


# --------------------------------------------------------------------------- sign in

def login(*, open_browser: Callable[[str], Any] = webbrowser.open, timeout: float = 300,
          http: httpx.Client | None = None, print_fn: Callable[[str], Any] = print) -> Credentials:
    """Run the browser sign-in and save credentials. Returns the new credentials."""
    previous = load_credentials()
    client_id = previous.client_id if previous else DYNAMIC_CLIENT_ID
    host = storage.host_id()
    verifier, challenge = make_pkce()
    state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)

    server = start_callback_server()
    redirect_uri = f"http://127.0.0.1:{server.server_address[1]}{CALLBACK_PATH}"
    url = build_authorize_url(
        client_id=client_id, host_id=host, redirect_uri=redirect_uri, state=state, nonce=nonce,
        code_challenge=challenge, id_token_hint=(previous.id_token or None) if previous else None,
    )
    try:
        print_fn(f"Waiting for sign-in on {redirect_uri}")
        print_fn("Opening your browser to sign in with ChatGPT.")
        print_fn(f"If it doesn't open, visit this address:\n  {url}")
        open_browser(url)
        if not server.done.wait(timeout):
            raise PersistentLLMError("Sign-in timed out. Run `persistentllm login` to try again.")
        result = server.result or {}
        print_fn("Authorization received. Finishing sign-in...")
    finally:
        server.shutdown()
        server.server_close()

    if "error" in result:
        raise PersistentLLMError(
            f"Sign-in was not completed: {result.get('error')} {result.get('error_description', '')}".strip())
    if not secrets.compare_digest(result.get("state", ""), state):
        raise PersistentLLMError("Sign-in failed: state did not match. Try again.")
    if "code" not in result:
        raise PersistentLLMError("Sign-in failed: no authorization code was returned.")

    # On first registration OpenAI returns the issued client_id on the callback.
    issued_client_id = result.get("client_id") or client_id
    if issued_client_id == DYNAMIC_CLIENT_ID:
        raise PersistentLLMError("Sign-in failed: OpenAI did not issue a client id for this app.")

    own_http = http is None
    http = http or httpx.Client(timeout=30)
    try:
        resp = http.post(TOKEN_URL, data={
            "grant_type": "authorization_code",
            "client_id": issued_client_id,
            "code": result["code"],
            "code_verifier": verifier,
            "redirect_uri": redirect_uri,
            "resource": RESOURCE,
        })
    finally:
        if own_http:
            http.close()
    body = _json_or_empty(resp)
    if resp.status_code != 200:
        raise PersistentLLMError(
            f"Could not finish sign-in ({resp.status_code}): {body.get('error') or resp.text[:200]}",
            code=body.get("error"))

    creds = credentials_from_token_response(issued_client_id, body, previous=None)
    if creds.id_token:
        try:
            claims = verify_id_token(creds.id_token, client_id=issued_client_id, nonce=nonce)
        except (jwt.PyJWTError, httpx.HTTPError) as exc:
            raise PersistentLLMError(f"Sign-in failed: couldn't verify OpenAI's ID token "
                                     f"({type(exc).__name__}: {exc}).") from exc
        creds.email = str(claims.get("email", ""))
    save_credentials(creds)
    if not creds.has_plan_scope:
        print_fn("Warning: plan usage was not granted, so requests can't use your ChatGPT plan. "
                 "Run `persistentllm login` again and allow plan usage.")
    return creds


def _json_or_empty(resp: httpx.Response) -> dict[str, Any]:
    try:
        data = resp.json()
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


# --------------------------------------------------------------------------- refresh

_refresh_lock = threading.Lock()


@contextmanager
def _file_lock(path: Path, timeout: float = 30) -> Iterator[None]:
    """A simple cross-process lock so two processes never race a rotating refresh token."""
    deadline = time.time() + timeout
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            break
        except FileExistsError:
            # Break stale locks left by a crashed process.
            try:
                if time.time() - path.stat().st_mtime > timeout:
                    path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.time() > deadline:
                raise PersistentLLMError("Timed out waiting for another PersistentLLM process to refresh.")
            time.sleep(0.1)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def refresh(creds: Credentials, http: httpx.Client) -> Credentials:
    resp = http.post(TOKEN_URL, data={
        "grant_type": "refresh_token",
        "client_id": creds.client_id,
        "refresh_token": creds.refresh_token,
        "resource": RESOURCE,
    })
    body = _json_or_empty(resp)
    if resp.status_code == 200:
        new = credentials_from_token_response(creds.client_id, body, previous=creds)
        save_credentials(new)
        return new
    error = body.get("error") or body.get("code") or ""
    if error in DEAD_REFRESH_ERRORS:
        save_credentials(creds.cleared())
        raise SignInRequired("Your sign-in expired. Run `persistentllm login` again.", code=error)
    if error == "invalid_client":
        raise PersistentLLMError("OpenAI rejected this app's client id. Delete credentials.json and "
                                 "sign in again.", code=error)
    raise PersistentLLMError(f"Could not refresh sign-in ({resp.status_code}): {error or resp.text[:200]}",
                             code=error or None)


def get_valid_credentials(http: httpx.Client) -> Credentials:
    """Load credentials and refresh them if they are about to expire."""
    creds = load_credentials()
    if not creds or not creds.signed_in:
        raise NotSignedIn("Not signed in. Run `persistentllm login` first.")
    if not creds.needs_refresh():
        return creds
    with _refresh_lock, _file_lock(storage.app_dir() / "refresh.lock"):
        creds = load_credentials()  # another process may have refreshed already
        if not creds or not creds.signed_in:
            raise NotSignedIn("Not signed in. Run `persistentllm login` first.")
        if creds.needs_refresh():
            creds = refresh(creds, http)
    return creds


# --------------------------------------------------------------------------- sign out

def logout(http: httpx.Client | None = None, print_fn: Callable[[str], Any] = print) -> None:
    creds = load_credentials()
    if not creds or not creds.refresh_token:
        print_fn("Already signed out.")
        return
    own_http = http is None
    http = http or httpx.Client(timeout=30)
    revoked = False
    try:
        config = http.get(OPENID_CONFIG_URL).raise_for_status().json()
        endpoint = config.get("revocation_endpoint")
        if endpoint:
            for attempt in range(3):
                resp = http.post(endpoint, data={
                    "token": creds.refresh_token,
                    "token_type_hint": "refresh_token",
                    "client_id": creds.client_id,
                })
                if resp.status_code == 200:
                    revoked = True
                    break
                if resp.status_code < 500:
                    break
                time.sleep(2 ** attempt)
    except httpx.HTTPError:
        revoked = False
    finally:
        if own_http:
            http.close()
    save_credentials(creds.cleared())
    if revoked:
        print_fn("Signed out and revoked this app's access.")
    else:
        print_fn("Signed out locally, but couldn't confirm revocation with OpenAI. You can disconnect "
                 "PersistentLLM in ChatGPT > Settings.")
