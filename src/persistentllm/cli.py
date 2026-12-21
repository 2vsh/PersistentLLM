"""Command line for PersistentLLM.

  persistentllm login            Sign in with ChatGPT in your browser
  persistentllm status           Show who is signed in and whether plan usage was granted
  persistentllm models           List the models your plan can use here
  persistentllm ask "question"   Ask one question (add --web to allow web search)
  persistentllm check            Run a quick end-to-end check, including web search
  persistentllm logout           Sign out and revoke this app's access

  persistentllm run "task" [--scope "plain words"] [--hours N] [--until confident|diminishing|time]
                                 Work on a task until it is truly done
  persistentllm tasks            List your tasks
  persistentllm show ID          Show a task's progress, plan and findings
  persistentllm resume ID        Continue a stopped or paused task
  persistentllm report ID        Print a finished task's report
  persistentllm needs ID         Pages waiting for you to open in Chrome (--skip N to skip one)
  persistentllm listen ID        Accept pages from the Chrome extension without running the task
  persistentllm pair             Show the Chrome extension pairing token and port
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time

from . import auth, inbox, storage
from . import tasks as T
from .client import PlanClient
from .engine import Engine, start_task
from .matching import urls_match
from .scope import STOP_RULES, interpret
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


def _engine(task: T.Task, client: PlanClient, args: argparse.Namespace,
            inbox_server: inbox.InboxServer | None = None) -> Engine:
    return Engine(task, client.respond, on_event=lambda m: print(m, flush=True),
                  wait_on_limit=not getattr(args, "no_wait", False), inbox=inbox_server)


def _start_inbox(task: T.Task) -> inbox.InboxServer | None:
    """Listen on 127.0.0.1 for pages sent by the Chrome extension while this task runs."""
    try:
        config = inbox.load_config()
    except Exception as exc:  # noqa: BLE001 - the task still works without the inbox
        print(f"Warning: couldn't set up the extension inbox: {exc}", flush=True)
        return None
    base = config["port"]
    for offset in range(6):
        port = base + offset
        if port > 65535:
            break
        try:
            server = inbox.InboxServer(tasks=[task], token=config["token"], port=port).start()
        except OSError:
            continue
        if offset:
            print(f"Extension inbox on 127.0.0.1:{server.port} (port {base} was busy; use this "
                  "port in the extension options).", flush=True)
        else:
            print(f"Extension inbox: 127.0.0.1:{server.port} (pair the Chrome extension with "
                  "`persistentllm pair`).", flush=True)
        return server
    print("Warning: couldn't start the extension inbox on 127.0.0.1; blocked pages still go on "
          "the needs-you list.", flush=True)
    return None


def _finish(task: T.Task) -> None:
    if task.status == T.FINISHED:
        print(f"\nFinished: {task.stop_reason}.")
        print(f"Report: {task.folder / 'report.md'}")
        print(f"Read it with: persistentllm report {task.id}")
    elif task.status == T.WAITING:
        print(f"\nPaused. Resume with: persistentllm resume {task.id}")
    waiting = task.waiting_pages(T.PAGE_WAITING)
    if waiting:
        print(f"Still waiting for you: {len(waiting)} page(s). See: persistentllm needs {task.id}")
        print(f"Send them any time with `persistentllm listen {task.id}`, then resume the task.")


def _helper_choice(value: str | None) -> str:
    value = (value or "").strip()
    return "" if value.lower() == "off" else value


def cmd_run(args: argparse.Namespace) -> None:
    overrides = {"max_hours": args.hours, "max_requests": args.max_requests,
                 "confidence": args.confidence, "depth": args.depth,
                 "stop_rules": args.until.split(",") if args.until else None}
    with PlanClient() as client:
        model = _pick_model(client, args.model)
        print("Reading your scope...", flush=True)
        scope = interpret(args.goal, args.scope or "", overrides, client.respond, model)
        task = start_task(args.goal, scope, model, web_search=not args.no_web,
                          helper_model=_helper_choice(args.helper_model))
        print(f"Task id: {task.id}")
        print(f"Files: {task.folder}")
        inbox_server = _start_inbox(task)
        try:
            task = _engine(task, client, args, inbox_server).run()
        except KeyboardInterrupt:
            print(f"\nStopped. Everything so far is saved. Resume with: persistentllm resume {task.id}")
            return
        finally:
            if inbox_server is not None:
                inbox_server.stop()
    _finish(task)


LISTEN_POLL_SECONDS = 0.5
REOPEN_HOURS = 0.25
REOPEN_REQUESTS = 30


def _reopen(task: T.Task) -> None:
    """Let a finished task read pages that arrived after its report, even if its budget is used up."""
    task.scope.max_hours = max(task.scope.max_hours, task.active_seconds / 3600 + REOPEN_HOURS)
    task.scope.max_requests = max(task.scope.max_requests, task.requests + REOPEN_REQUESTS)
    task.status = T.STOPPED
    report = task.folder / "report.md"
    if report.exists():
        shutil.copy2(report, task.folder / f"report-round-{task.rounds}.md")
    task.save()
    task.log("reopened", pages=len(task.waiting_pages(T.PAGE_ARRIVED)))
    print("Reopening this finished task to read the pages you sent. The old report is kept as "
          f"report-round-{task.rounds}.md.")


def cmd_resume(args: argparse.Namespace) -> None:
    task = T.load_task(args.id)
    if task.status == T.FINISHED and task.waiting_pages(T.PAGE_ARRIVED):
        _reopen(task)
    if task.status == T.FINISHED:
        print(f"{task.id} is already finished. Read it with: persistentllm report {task.id}")
        return
    if args.hours:
        task.scope.max_hours = task.active_seconds / 3600 + args.hours
        task.save()
    if args.helper_model is not None:
        task.helper_model = _helper_choice(args.helper_model)
        task.save()
    with PlanClient() as client:
        inbox_server = _start_inbox(task)
        try:
            task = _engine(task, client, args, inbox_server).run()
        except KeyboardInterrupt:
            print(f"\nStopped. Resume with: persistentllm resume {task.id}")
            return
        finally:
            if inbox_server is not None:
                inbox_server.stop()
    _finish(task)


def cmd_tasks(_args: argparse.Namespace) -> None:
    items = T.list_tasks()
    if not items:
        print("No tasks yet. Start one with: persistentllm run \"your task\"")
        return
    for t in items:
        print(f"{t.id:55} {t.status:18} round {t.rounds:3}  {len(t.findings):4} findings  "
              f"{t.last_confidence:.0%}")


def cmd_show(args: argparse.Namespace) -> None:
    t = T.load_task(args.id)
    print(f"{t.goal}\n")
    print(f"Status: {t.status}{' (' + t.stop_reason + ')' if t.stop_reason else ''}")
    print(f"Scope: {t.scope.describe()}")
    print(f"Rounds {t.rounds}, requests {t.requests}, {t.active_seconds / 60:.0f} min of work, "
          f"confidence {t.last_confidence:.0%}")
    print(f"Tokens: {t.tokens_text()}")
    if t.helper_model or t.helper_requests:
        print(f"Helper model: {t.helper_model or 'off'}, {t.helper_requests} of the requests")
    print(f"Files: {t.folder}\n")
    print("Questions:")
    for i in t.items:
        print(f"  [{'x' if i.status == 'done' else '-' if i.status == 'dropped' else ' '}] {i.id}: {i.text}")
    print(f"\nFindings ({len(t.findings)}):")
    for f in t.findings[-args.last:]:
        print(f"  {f.id} ({f.confidence}): {f.text}")
    if t.assessments and t.assessments[-1].gaps:
        print("\nGaps it still sees:")
        for g in t.assessments[-1].gaps:
            print(f"  - {g}")


def cmd_report(args: argparse.Namespace) -> None:
    t = T.load_task(args.id)
    path = t.folder / "report.md"
    if not path.exists():
        print(f"No report yet ({t.status}). Use `persistentllm show {t.id}` to see progress.")
        return
    print(path.read_text(encoding="utf-8-sig"))


def cmd_needs(args: argparse.Namespace) -> None:
    t = T.load_task(args.id)
    entries = t.ordered_waiting()
    if args.skip is not None:
        if not entries or not (1 <= args.skip <= len(entries)):
            raise PersistentLLMError(f"No page #{args.skip} on the needs-you list "
                                     f"(there are {len(entries)}).")
        entry = entries[args.skip - 1]
        if entry.status == T.PAGE_WAITING:
            entry.status = T.PAGE_SKIPPED
            t.save()
            # Also kept in a side file so a task running in another terminal picks it up
            # instead of overwriting it on its next save.
            skipped = t.external_skips()
            if not any(urls_match(entry.url, u) for u in skipped):
                skipped.append(entry.url)
                storage.write_private_json(t.folder / "skipped.json", {"urls": skipped})
            t.log("needs_skipped", url=entry.url)
            print(f"Skipped: {entry.url}")
        else:
            print(f"Page #{args.skip} is already {entry.status}: {entry.url}")
        return
    if not entries:
        print("No pages need you for this task.")
        return
    labels = {T.PAGE_WAITING: "waiting for you", T.PAGE_SKIPPED: "skipped",
              T.PAGE_ARRIVED: "arrived — ready to read in the next research round",
              T.PAGE_READ: "read (opened by you)"}
    print(f"Pages for {t.id} ({t.goal[:80]}):")
    for i, entry in enumerate(entries, 1):
        print(f"  {i}. [{labels.get(entry.status, entry.status)}] {entry.url}")
        if entry.why:
            print(f"       why: {entry.why}")
        if entry.error and entry.status == T.PAGE_WAITING:
            print(f"       blocked: {entry.error}")
        if entry.final_url and entry.final_url != entry.url:
            print(f"       opened at: {entry.final_url}")
        if entry.title and entry.status in (T.PAGE_ARRIVED, T.PAGE_READ):
            print(f"       title: {entry.title}")
    if any(entry.status == T.PAGE_WAITING for entry in entries):
        print(f"\nSkip a page you don't want: persistentllm needs {t.id} --skip N")


def cmd_listen(args: argparse.Namespace) -> None:
    """Accept pages for a task that isn't running. Uses no ChatGPT plan usage."""
    task = T.load_task(args.id)
    if not task.waiting_pages(T.PAGE_WAITING):
        print("No pages are waiting for you on this task.")
        return
    config = inbox.load_config()
    try:
        server = inbox.InboxServer(tasks=[task], token=config["token"], port=config["port"]).start()
    except OSError:
        raise PersistentLLMError(f"Port {config['port']} is busy. If a task is running, it is already "
                                 "accepting pages: use the extension now.") from None
    print(f"Listening on 127.0.0.1:{server.port} for {len(task.waiting_pages(T.PAGE_WAITING))} page(s):")
    for w in task.waiting_pages(T.PAGE_WAITING):
        print(f"  {w.url}")
    print("Open one in Chrome and press the extension shortcut. Press Ctrl+C when you're done.", flush=True)
    path = task.folder / "task.json"
    # The engine is only used to move pages onto the task; it never calls the model here.
    engine = Engine(task, None, on_event=lambda m: print(m, flush=True), inbox=server)
    seen = path.stat().st_mtime_ns
    try:
        while task.waiting_pages(T.PAGE_WAITING):
            time.sleep(LISTEN_POLL_SECONDS)
            if path.stat().st_mtime_ns != seen:   # changed by another terminal: don't overwrite it
                task = T.load_task(task.id)
                if task.status == T.RUNNING:
                    print("This task is running in another terminal now, so listening stopped here.")
                    return
                with server.lock:
                    server.tasks = [task]
                engine.task = task
            engine._drain_inbox()
            seen = path.stat().st_mtime_ns
    except KeyboardInterrupt:
        engine._drain_inbox()
    finally:
        server.stop()
    arrived = len(task.waiting_pages(T.PAGE_ARRIVED))
    print(f"{arrived} page(s) ready to read." + (f" Continue with: persistentllm resume {task.id}"
                                                if arrived else ""))


def cmd_pair(_args: argparse.Namespace) -> None:
    config = inbox.load_config()
    print("Chrome extension pairing (load the `extension/` folder in the PersistentLLM repo):")
    print(f"  Inbox address: http://127.0.0.1:{config['port']}")
    print(f"  Pairing token: {config['token']}")
    print("Paste both into the extension's options page (chrome://extensions > PersistentLLM >")
    print("Details > Extension options). The inbox listens during `run`, `resume` and `listen`.")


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

    p = sub.add_parser("run", help="Work on a task until it is truly done")
    p.add_argument("goal", help="The task, in your own words. Scope words here count too.")
    p.add_argument("--scope", help='How far to go, in plain words, e.g. "until you are very sure, max 5 hours"')
    p.add_argument("--hours", type=float, help="Hard limit on working time")
    p.add_argument("--max-requests", type=int, help="Hard limit on model requests")
    p.add_argument("--until", help=f"Stop rule(s), comma separated: {', '.join(STOP_RULES)}")
    p.add_argument("--confidence", type=float, help="Confidence target 0.5-0.99 for the confident rule")
    p.add_argument("--depth", choices=["quick", "thorough", "exhaustive"])
    p.add_argument("--model")
    p.add_argument("--helper-model", metavar="SLUG",
                   help="Let a second, cheaper model read long pages (off by default)")
    p.add_argument("--no-web", action="store_true", help="Don't offer OpenAI's built-in web search")
    p.add_argument("--no-wait", action="store_true", help="On a usage limit, pause and exit instead of waiting")
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("resume", help="Continue a stopped or paused task")
    p.add_argument("id")
    p.add_argument("--hours", type=float, help="Give it this many more hours")
    p.add_argument("--helper-model", metavar="SLUG", help="Change the page-reading helper (or: off)")
    p.add_argument("--no-wait", action="store_true")
    p.set_defaults(fn=cmd_resume)
    sub.add_parser("tasks", help="List tasks").set_defaults(fn=cmd_tasks)
    p = sub.add_parser("show", help="Show a task's progress")
    p.add_argument("id")
    p.add_argument("--last", type=int, default=30, help="How many recent findings to show")
    p.set_defaults(fn=cmd_show)
    p = sub.add_parser("report", help="Print a finished task's report")
    p.add_argument("id")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("needs", help="Show pages waiting for you to open in Chrome")
    p.add_argument("id")
    p.add_argument("--skip", type=int, metavar="N", help="Skip page number N on the list")
    p.set_defaults(fn=cmd_needs)
    p = sub.add_parser("listen", help="Accept pages from the Chrome extension without running the task")
    p.add_argument("id")
    p.set_defaults(fn=cmd_listen)
    sub.add_parser("pair", help="Show the Chrome extension pairing token and port").set_defaults(
        fn=cmd_pair)

    args = parser.parse_args(argv)
    try:
        args.fn(args)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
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
