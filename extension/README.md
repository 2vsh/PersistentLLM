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
4. The shortcut is **Ctrl+Shift+Y** (Mac: **Command+Shift+Y**). Change it at
   `chrome://extensions/shortcuts` if it clashes with another extension.

## Use

- Start or resume a task (`persistentllm run ...` / `persistentllm resume ID`). The inbox
  listens on `127.0.0.1` while the task is running.
- For a paused or finished task, run `persistentllm listen ID` instead, send the pages, then
  `persistentllm resume ID`. A finished task reopens, reads them and writes a new report.
- When PersistentLLM says a page needs you, run `persistentllm needs ID` to see the list.
- Open the first waiting page in your normal Chrome and pass any bot check yourself.
- Press **Ctrl+Shift+Y**. The page's title, URL and visible text are sent to the app and the
  next waiting page opens in a new tab. Repeat.
- In the next research round the model is told the page arrived and reads it with `fetch_page`.

Permissions: `activeTab` and `scripting` (read the visible page only when you press the shortcut),
`storage` (remember port and token), and host access only to `http://127.0.0.1/*`.
