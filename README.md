# PersistentLLM

A local assistant that keeps working on a task until it is truly done, paid for by your ChatGPT plan through OpenAI's **Sign in with ChatGPT**. It runs on your own computer (Mac or Windows), so your data goes only to OpenAI.

## Status

| Step | What | State |
|---|---|---|
| 1 | Sign in with ChatGPT, stream replies, handle usage limits | **this version** |
| 2 | The "keep going" engine: task + scope, loop, checkpoints, resume after limits | planned |
| 3 | Research tools (search, page reading, forums, sources) and a cited final report | planned |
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
