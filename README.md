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
pip install -e ".[browser]"    # optional: visible-Chrome fallback for sites that block the reader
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
- **Helper model (optional, experimental).** `--helper-model SLUG` lets a second, cheaper model read pages over 8,000 characters. It reads the page in parts (up to about 240,000 characters) and returns facts, each with an exact quote. Facts whose quote isn't on the page are dropped, and numbers missing from the quote are flagged. The main model still plans, judges, reviews and writes the report, and can read the original text at any time. A helper can miss details, so it is off unless you ask for it. `resume ID --helper-model SLUG` turns it on for an existing task, and `off` turns it off. Its requests count toward `--max-requests`. `persistentllm models` lists the models you can use.
- **Tokens.** `show` and the report give the task's total tokens as reported by OpenAI. If some requests didn't report theirs (such as those made before this was added), it says how many are counted. The short request that reads your scope before a task starts isn't counted. For how much of your plan's limits is used, see ChatGPT > Settings > Usage.

```bash
persistentllm tasks          # list tasks
persistentllm show ID        # plan, findings, tokens used, remaining gaps (an ID prefix works)
persistentllm resume ID      # continue; --hours 2 gives it 2 more hours
persistentllm report ID      # print the final report
persistentllm needs ID       # pages waiting for you to open in Chrome (--skip N skips one)
persistentllm listen ID      # accept pages from the Chrome extension without running the task
persistentllm pair           # show the Chrome extension pairing token and port
```

Each task's files are in `<data folder>/tasks/<ID>/`: `task.json` (state), `log.jsonl` (what happened, with the tokens each request used), `report.md`, and `pages/` (pages you opened for it).

**Research depth.** The model searches with OpenAI's built-in web search, then reads the pages that matter in full with its own reader: HTML pages, PDFs (it can jump to pages, for example install instructions), and whole Reddit threads with every comment. It only reads public sites, never local or private network addresses. Every page it reads is logged in the task's sources, and the report marks which sources were read in full and how each was read (fast reader, browser, or opened by you).

**Blocked sites and "needs you".** Some sites refuse the fast reader (403) or show a bot check. If the optional browser extra is installed, the page is retried in visible Chrome (Playwright, `channel="chrome"`) with its own saved profile inside PersistentLLM's data folder. The browser is read-only (GET/HEAD only, scrolling and "read more" clicks), waits up to 20 seconds for a check to clear, and checks every request against the public-address rule. If the page still can't be read, it goes on the task's "needs you" list (up to 10 waiting pages, most useful first), research keeps going, and the terminal says when a page was added. Pages that never arrive are marked as not read in the report.

**Chrome extension (pages you open).** In the `extension/` folder is a Manifest V3 extension for your everyday Chrome. Run `persistentllm pair` and paste the port and pairing token into the extension's options. While a task is running (or `persistentllm listen ID` is, which uses no plan usage), open a waiting page, pass any check yourself, and press **Alt+Shift+S** (Mac: **Option+Shift+S**): the page's title, URL and visible text are sent to the app on `127.0.0.1` and the next waiting page opens in a new tab. Tabs that aren't on the list are ignored. The next research round is told which pages arrived and reads them with `fetch_page` (`find` and `start` work). Pairing details: [extension/README.md](extension/README.md).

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

The browser fallback is optional: `pip install -e ".[dev,browser]"` installs Playwright; it uses the Chrome already installed on your computer (`channel="chrome"`). Without it, blocked pages still go on the needs-you list and everything else works as before.
