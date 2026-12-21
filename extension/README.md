# PersistentLLM Page Sender (Chrome extension)

Sends pages that are on a task's "needs you" list from your everyday Chrome to PersistentLLM
on this computer. Tabs that are not on the list are ignored. Requires Chrome and Manifest V3.

## Install (unpacked)

1. In the PersistentLLM repo, run `persistentllm pair` (in the venv) and copy the pairing token
   and port it prints.
2. Open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked**, and pick
   this `extension/` folder.
3. Open the extension's **Details > Extension options**, paste the port and pairing token, click
   **Save**, then **Check connection**.
4. The shortcut is **Alt+Shift+S** (Mac: **Option+Shift+S**). Change it at
   `chrome://extensions/shortcuts` if it clashes with another extension.

## Use

- Start or resume a task (`persistentllm run ...` / `persistentllm resume ID`). The inbox
  listens on `127.0.0.1` while the task is running.
- For a paused or finished task, run `persistentllm listen ID` instead, send the pages, then
  `persistentllm resume ID`. A finished task reopens, reads them and writes a new report.
- When PersistentLLM says a page needs you, run `persistentllm needs ID` to see the list.
- Open the first waiting page in your normal Chrome and pass any bot check yourself.
- Press **Alt+Shift+S**. The page's title, URL and visible text are sent to the app and the
  next waiting page opens in a new tab. Repeat.
- In the next research round the model is told the page arrived and reads it with `fetch_page`.

The icon shows a badge for 4 seconds after each press (pin the extension to see it):

| Badge | Meaning |
|---|---|
| `OK` | The page was sent |
| `n/a` | This tab isn't on the waiting list, or its page was already sent |
| `0` | Connected, but no pages are waiting |
| `off` | Nothing is listening: start a task or run `persistentllm listen ID` |
| `pair` | The pairing token is missing or wrong |
| `empty` | The page had no visible text |
| `!` | The app refused the page, or it couldn't be read |

Permissions: `activeTab` and `scripting` (read the visible page only when you press the shortcut),
`storage` (remember port and token), and host access only to `http://127.0.0.1/*`.
