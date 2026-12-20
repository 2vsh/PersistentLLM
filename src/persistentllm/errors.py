"""Errors raised by PersistentLLM, sorted by what the caller should do next."""

from __future__ import annotations


class PersistentLLMError(Exception):
    """Base class. `code` is OpenAI's error code when there is one."""

    def __init__(self, message: str, code: str | None = None, request_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.request_id = request_id


class NotSignedIn(PersistentLLMError):
    """No usable credentials. Run `persistentllm login`."""


class SignInRequired(PersistentLLMError):
    """Credentials were revoked or the refresh token is dead. Sign in again."""


class UsageLimitReached(PersistentLLMError):
    """Your ChatGPT plan limit was hit. Pause; do not retry in a loop.

    OpenAI does not say when the limit resets, so a long-running task should
    save its state and try again later (for example after 30 to 60 minutes).
    """


class NotEligible(PersistentLLMError):
    """This account, workspace or region cannot use plan usage in other apps."""


class TemporarilyUnavailable(PersistentLLMError):
    """A temporary failure on OpenAI's side. Retry with backoff; keep credentials."""


class UnsupportedRequest(PersistentLLMError):
    """The request used an option this flow does not support. Fix the request."""

    def __init__(self, message: str, code: str | None = None, request_id: str | None = None,
                 param: str | None = None):
        super().__init__(message, code, request_id)
        self.param = param


class IncompleteResponse(PersistentLLMError):
    """The stream ended without `response.completed`."""


_BY_CODE: dict[str, type[PersistentLLMError]] = {
    "subscription_sharing_usage_limit_exceeded": UsageLimitReached,
    "subscription_sharing_user_not_eligible": NotEligible,
    "subscription_sharing_usage_unavailable": TemporarilyUnavailable,
    "subscription_sharing_user_unavailable": TemporarilyUnavailable,
    "subscription_sharing_unsupported_capability": UnsupportedRequest,
    "subscription_sharing_route_not_supported": UnsupportedRequest,
    "subscription_sharing_invalid_user": SignInRequired,
    "chatpass_v2_scope_not_authorized": NotEligible,
    "chatpass_v2_invalid_authorization_context": NotEligible,
}

_BY_STATUS: dict[int, type[PersistentLLMError]] = {
    401: SignInRequired,
    403: NotEligible,
    429: UsageLimitReached,
    500: TemporarilyUnavailable,
    502: TemporarilyUnavailable,
    503: TemporarilyUnavailable,
    504: TemporarilyUnavailable,
}

_HINTS: dict[type[PersistentLLMError], str] = {
    UsageLimitReached: "Your ChatGPT plan usage limit was reached. Check ChatGPT > Settings > Usage, "
                       "then try again later.",
    NotEligible: "This ChatGPT account can't use its plan in other apps (account, workspace, "
                 "region or permission). Check that you granted plan usage when signing in.",
    SignInRequired: "Your sign-in is no longer valid. Run `persistentllm login` again.",
    TemporarilyUnavailable: "OpenAI is temporarily unavailable for plan usage. Try again shortly.",
}


def from_api_error(status: int | None, code: str | None, message: str | None,
                   request_id: str | None = None, param: str | None = None) -> PersistentLLMError:
    """Map an HTTP status and/or OpenAI error code to the right exception."""
    cls = _BY_CODE.get(code or "") or _BY_STATUS.get(status or 0) or PersistentLLMError
    text = message or _HINTS.get(cls) or f"Request failed (status {status}, code {code})."
    if cls is UnsupportedRequest:
        return UnsupportedRequest(text, code, request_id, param=param)
    return cls(text, code, request_id)


def hint(exc: PersistentLLMError) -> str:
    return _HINTS.get(type(exc), "")
