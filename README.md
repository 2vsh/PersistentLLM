# PersistentLLM

A local assistant that keeps working on a task until it is truly done, paid for by your ChatGPT plan through OpenAI's **Sign in with ChatGPT**. It runs on your own computer (Mac or Windows), so your data goes only to OpenAI.

## Status

| Step | What | State |
|---|---|---|
| 1 | Sign in with ChatGPT, stream replies, handle usage limits | done |
| 2 | The "keep going" engine: task + scope, loop, checkpoints, resume after limits | done |
| 3 | Research depth: page/PDF/forum reader, skeptic review before stopping, source tracking | **this version** |
| 4 | Simple local web page to start and watch tasks | optional |

## Install

You need Python 3.10 or newer ([python.org](https://www.python.org/downloads/); on Windows tick "Add python.exe to PATH").

```bash
git clone https://github.com/2vsh/PersistentLLM.git
cd PersistentLLM
python3 -m venv .venv          # Windows: py -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e .
```

## Try it

```bash
persistentllm login     # opens your browser; allow "use your ChatGPT plan"
persistentllm check     # signs-in check, model list, a streamed reply, and a web search test
persistentllm models    # list models; pick one with --set-default SLUG
persistentllm ask "What's the bolt pattern on an S650 Mustang?"
persistentllm ask --web "Find forum threads about a Whipple on an S650 with a Dark Horse bumper"
persistentllm logout
```

## Run a task until it's done

```bash
persistentllm run "Research fitment for a Whipple supercharger on an S650 Mustang with a Dark Horse front bumper: OEM and aftermarket options, forum reports, mix-and-match builds, considerations" --scope "keep going until you're very sure, max 5 hours"
```

- **Scope in plain words.** Put it in `--scope` (or right in the task). The model turns it into stopping rules: "until you're very sure" means a high confidence target, "until returns decline" means stop when rounds stop finding new things, and "5 hours" is a hard time limit.
- **Scope as settings.** `--hours 5`, `--max-requests 300`, `--until confident,diminishing` (or `time`), `--confidence 0.95`, `--depth quick|thorough|exhaustive`. Settings always win over plain words.
- **How it works.** Round 1 breaks the task into a plan of questions. Every round after that works the most important open questions, records findings with sources and confidence, adds follow-up questions, and ends with an honest self-check of its confidence and the gaps left. It stops when your scope says so, then writes a detailed report with sources, risks, conflicting info and open questions.
- **Nothing is lost.** Everything is saved as it happens. Ctrl+C stops it, and `persistentllm resume ID` continues it. When your ChatGPT usage limit is hit, it waits (30, then 60, then 120 minutes) and carries on. Waiting doesn't count against your time limit. Use `--no-wait` to pause and exit instead.

```bash
persistentllm tasks          # list tasks
persistentllm show ID        # plan, findings, remaining gaps (an ID prefix works)
persistentllm resume ID      # continue; --hours 2 gives it 2 more hours
persistentllm report ID      # print the final report
```

Each task's files are in `<data folder>/tasks/<ID>/`: `task.json` (state), `log.jsonl` (what happened), `report.md`.

**Research depth.** The model searches with OpenAI's built-in web search, then reads the pages that matter in full with its own reader: HTML pages, PDFs (it can jump to pages, for example install instructions), and whole Reddit threads with every comment. It only reads public sites, never local or private network addresses. Every page it reads is logged in the task's sources, and the report marks which sources were read in full.

**No early exits.** When the task looks finished, a separate skeptical review checks the findings for anything unverified, missing or vague. Each gap becomes a new question, and work continues. A task can't stop on confidence while questions are still open. The number of reviews depends on depth: 1 for quick, 3 for thorough, 6 for exhaustive. Hard time and request limits always apply.

## How the ChatGPT connection works

Since OpenAI's DevDay (September 2026), open-source apps that run on your own computer can use your ChatGPT plan without any approval from OpenAI ([OpenAI docs](https://developers.openai.com/siwc/token-sharing-open-source)).

- Sign-in is OAuth with PKCE through `auth.openai.com`, with a one-time callback to `http://127.0.0.1:1455`. The first sign-in registers this app and OpenAI issues it a client id, which is saved and reused.
- You must allow the **plan usage** permission (`chatgpt.tokens.use.direct`) on the consent screen. `persistentllm status` shows whether you did.
- Requests go to the Responses API with `store: false` and `stream: true`. Options like `temperature` and `max_output_tokens` aren't supported on this route, so the client strips them.
- **Limits.** On ChatGPT Plus, PersistentLLM shares your 5-hour and weekly limits with ChatGPT itself and every other connected app. You can cap this app as a percentage of weekly usage in ChatGPT > Settings > Usage. When a limit is hit the app stops cleanly with a clear message and never retries in a loop. Long tasks (step 2) will save their state and resume later.

## Where your data lives

Credentials and settings are in one folder that only your user account can read:

- macOS: `~/Library/Application Support/PersistentLLM`
- Windows: `%APPDATA%\PersistentLLM`

Set `PERSISTENTLLM_HOME` to use another folder. Tokens are never logged or put in URLs.

## Development

```bash
pip install -e ".[dev]"
pytest
```
