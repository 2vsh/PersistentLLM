const $ = (id) => document.getElementById(id);

async function load() {
  const data = await chrome.storage.local.get({ port: 8765, token: "" });
  $("port").value = data.port;
  $("token").value = data.token;
}

async function save() {
  const port = Number($("port").value) || 8765;
  const token = $("token").value.trim();
  await chrome.storage.local.set({ port, token });
  $("status").textContent = "Saved.";
}

async function check() {
  const port = Number($("port").value) || 8765;
  const token = $("token").value.trim();
  const list = $("pages");
  list.textContent = "";
  try {
    const r = await fetch(`http://127.0.0.1:${port}/needs`, {
      headers: { "X-PersistentLLM-Token": token }
    });
    const body = await r.json().catch(() => ({}));
    if (!r.ok || !body.ok) {
      $("status").textContent = `The app answered ${r.status}: ${body.error || "error"}`;
      return;
    }
    const pages = body.pages || [];
    $("status").textContent = pages.length
      ? `Connected. ${pages.length} page(s) waiting.`
      : "Connected. No pages are waiting right now.";
    for (const page of pages) {
      const li = document.createElement("li");
      const a = document.createElement("a");
      a.href = page.url;
      a.textContent = page.url;
      a.target = "_blank";
      a.rel = "noreferrer";
      li.appendChild(a);
      if (page.why) {
        const span = document.createElement("span");
        span.textContent = " — " + page.why;
        li.appendChild(span);
      }
      list.appendChild(li);
    }
  } catch (e) {
    $("status").textContent = "Nothing is listening on this port. "
      + "Start a task, or run: persistentllm listen ID";
  }
}

$("save").addEventListener("click", save);
$("check").addEventListener("click", check);
load().then(check);
