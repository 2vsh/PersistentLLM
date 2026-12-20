"""Command line for PersistentLLM.

  persistentllm login            Sign in with ChatGPT in your browser
  persistentllm status           Show who is signed in and whether plan usage was granted
  persistentllm models           List the models your plan can use here
  persistentllm ask "question"   Ask one question (add --web to allow web search)
  persistentllm check            Run a quick end-to-end check, including web search
  persistentllm logout           Sign out and revoke this app's access
"""

from __future__ import annotations

import argparse
import sys
import time

from . import auth, storage
from .client import PlanClient
from .errors import PersistentLLMError, UsageLimitReached, hint

SETTINGS_FILE = "settings.json"


def _settings() -> dict:
    return storage.read_json(storage.app_dir() / SETTINGS_FILE) or {}


def _save_settings(data: dict) -> None:
    storage.write_private_json(storage.app_dir() / SETTINGS_FILE, data)


def _pick_model(client: PlanClient, requested: str | None) -> str:
    if requested:
        return requested
    saved = _settings().get("model")
    if saved:
        return saved
    models = client.list_models()
    if not models:
        raise PersistentLLMError("Your account doesn't list any models for this app.")
    return models[0].slug


def cmd_login(_args: argparse.Namespace) -> None:
    creds = auth.login()
    who = f" as {creds.email}" if creds.email else ""
    print(f"Signed in{who}.")
    if creds.has_plan_scope:
        print("Plan usage granted: requests will use your ChatGPT plan.")


def cmd_logout(_args: argparse.Namespace) -> None:
    auth.logout()


def cmd_status(_args: argparse.Namespace) -> None:
    creds = auth.load_credentials()
    if not creds or not creds.signed_in:
        print("Not signed in. Run `persistentllm login`.")
        return
    print(f"Signed in{' as ' + creds.email if creds.email else ''}.")
    print(f"Plan usage granted: {'yes' if creds.has_plan_scope else 'no'}")
    remaining = int(creds.expires_at - time.time())
    print(f"Access token: {'valid for ' + str(remaining // 60) + ' min' if remaining > 0 else 'expired (refreshes automatically)'}")
    model = _settings().get("model")
    print(f"Default model: {model or '(first model your plan lists)'}")
    print(f"Data folder: {storage.app_dir()}")


def cmd_models(args: argparse.Namespace) -> None:
    with PlanClient() as client:
        models = client.list_models()
    if not models:
        print("No models listed for this account.")
        return
    default = _settings().get("model")
    for m in models:
        mark = " (default)" if m.slug == default else ""
        print(f"{m.slug:30} {m.display_name}{mark}")
    if args.set_default:
        if args.set_default not in {m.slug for m in models}:
            raise PersistentLLMError(f"{args.set_default} isn't in your model list.")
        settings = _settings()
        settings["model"] = args.set_default
        _save_settings(settings)
        print(f"Default model set to {args.set_default}.")


def cmd_ask(args: argparse.Namespace) -> None:
    tools = [{"type": "web_search"}] if args.web else None
    with PlanClient() as client:
        model = _pick_model(client, args.model)
        result = client.respond(model=model, input=args.prompt, tools=tools,
                                on_text=lambda t: print(t, end="", flush=True))
    print()
    if args.web:
        print(f"\n[web search {'used' if result.used_web_search else 'not used'}]", file=sys.stderr)


def cmd_check(args: argparse.Namespace) -> None:
    """Prove each piece works, and report what doesn't."""
    ok = True

    def step(name: str, fn):
        nonlocal ok
        try:
            detail = fn()
            print(f"  PASS  {name}{': ' + detail if detail else ''}")
            return True
        except UsageLimitReached as exc:
            print(f"  STOP  {name}: {exc}")
            raise
        except PersistentLLMError as exc:
            ok = False
            print(f"  FAIL  {name}: {exc} {('(' + exc.code + ')') if exc.code else ''}")
            return False

    print("PersistentLLM check")
    creds = auth.load_credentials()
    if not creds or not creds.signed_in:
        print("  FAIL  signed in: run `persistentllm login` first")
        sys.exit(1)
    print(f"  PASS  signed in{' as ' + creds.email if creds.email else ''}")
    print(f"  {'PASS' if creds.has_plan_scope else 'FAIL'}  plan usage granted")

    with PlanClient() as client:
        state: dict = {}

        def models():
            ms = client.list_models()
            state["model"] = args.model or _settings().get("model") or (ms[0].slug if ms else None)
            return f"{len(ms)} models, using {state['model']}"

        if not step("list models", models) or not state.get("model"):
            sys.exit(1)

        def reply():
            r = client.respond(model=state["model"], input="Reply with exactly: ready")
            return repr(r.text.strip()[:40])

        step("streamed reply", reply)

        def web():
            r = client.respond(
                model=state["model"], tools=[{"type": "web_search"}],
                input="Search the web and tell me today's top headline from a major news site, "
                      "with its URL. Keep it to one line.")
            if not r.used_web_search:
                raise PersistentLLMError("the model answered without searching")
            return r.text.strip()[:120]

        if not step("built-in web search", web):
            print("        Web search isn't available through your plan here. PersistentLLM will "
                  "use its own search tool instead (planned in step 3).")
    print("All checks passed." if ok else "Some checks failed (see above).")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="persistentllm", description="Work on tasks until they're truly done.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("login", help="Sign in with ChatGPT").set_defaults(fn=cmd_login)
    sub.add_parser("logout", help="Sign out and revoke access").set_defaults(fn=cmd_logout)
    sub.add_parser("status", help="Show sign-in status").set_defaults(fn=cmd_status)
    p = sub.add_parser("models", help="List available models")
    p.add_argument("--set-default", metavar="SLUG", help="Use this model by default")
    p.set_defaults(fn=cmd_models)
    p = sub.add_parser("ask", help="Ask one question")
    p.add_argument("prompt")
    p.add_argument("--model")
    p.add_argument("--web", action="store_true", help="Allow OpenAI's web search tool")
    p.set_defaults(fn=cmd_ask)
    p = sub.add_parser("check", help="Run an end-to-end check")
    p.add_argument("--model")
    p.set_defaults(fn=cmd_check)

    args = parser.parse_args(argv)
    try:
        args.fn(args)
    except PersistentLLMError as exc:
        extra = hint(exc)
        print(f"\nError: {exc}", file=sys.stderr)
        if extra and extra != str(exc):
            print(extra, file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
