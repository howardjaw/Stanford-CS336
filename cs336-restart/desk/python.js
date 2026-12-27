const $ = (id) => document.getElementById(id);

export function pythonConsole({ icon, runFile, current }) {
  const command = $("command"),
    log = $("log"),
    panel = $("console"),
    bar = $("resize");
  let ready = false,
    busy = false,
    child,
    watchdog,
    more = false,
    raw = [],
    history = [],
    historyIndex = 0,
    pending = "",
    lastMode;
  function reveal(value, focus = false) {
    panel.hidden = bar.hidden = !value;
    $("terminal").setAttribute("aria-pressed", value);
    if (focus && value) command.focus();
  }
  function fit(value) {
    const max = Math.max(
      110,
      $("bench").clientHeight - ($("task").hidden ? 0 : $("task").offsetHeight) - 132,
    );
    const size = Math.max(110, Math.min(max, value));
    panel.style.setProperty("--height", size + "px");
    bar.setAttribute("aria-valuenow", Math.round(size));
    bar.setAttribute("aria-valuemax", max);
    bar.setAttribute("aria-valuemin", "110");
  }
  bar.onpointerdown = (event) => {
    bar.setPointerCapture(event.pointerId);
    bar.classList.add("drag");
  };
  bar.onlostpointercapture = () => bar.classList.remove("drag");
  bar.onpointermove = (event) => {
    if (bar.hasPointerCapture(event.pointerId))
      fit($("bench").getBoundingClientRect().bottom - event.clientY);
  };
  bar.onkeydown = (e) => {
    if (["ArrowUp", "ArrowDown"].includes(e.key)) {
      e.preventDefault();
      fit(panel.offsetHeight + (e.key === "ArrowUp" ? 20 : -20));
    }
  };
  bar.ondblclick = () => panel.style.removeProperty("--height");
  function draw({ kind, text, prefix }) {
    const line = document.createElement(prefix ? "div" : "span");
    line.className = kind;
    if (prefix) {
      const p = document.createElement("span");
      p.textContent = prefix;
      line.append(p);
    }
    if (kind === "stdout" && $("invisible").getAttribute("aria-pressed") === "true") {
      text = text.replace(/[\x00-\x20\x7f]/g, (c) =>
        c === "\n"
          ? "↵\n"
          : c === " "
            ? "·"
            : c === "\x7f"
              ? "␡"
              : String.fromCodePoint(0x2400 + c.charCodeAt(0)),
      );
    }
    line.append(document.createTextNode(text));
    log.append(line);
  }
  function add(kind, text, prefix) {
    const item = { kind, text, prefix };
    raw.push(item);
    draw(item);
    if (raw.length > 850) {
      raw = raw.slice(-650);
      log.replaceChildren();
      raw.forEach(draw);
    }
    log.scrollTop = log.scrollHeight;
  }
  function resetLog() {
    raw = [];
    log.replaceChildren();
    $("elapsed").textContent = "";
  }
  function update() {
    const run = $("run"),
      doc = current();
    run.disabled = !busy && (!ready || !doc?.name.endsWith(".py"));
    run.classList.toggle("running", busy);
    run.querySelector("svg").replaceWith(icon(busy ? "Square" : "Play"));
    run.querySelector("span").textContent = busy ? "Stop" : "Run";
    run.querySelector("kbd").hidden = busy;
    run.title = busy
      ? "Stop and restart Python"
      : doc?.name.endsWith(".py")
        ? "Run file (⌘Enter)"
        : "Select a .py file to run";
    $("dot").className = ready && !busy ? "ready" : "";
    command.disabled = $("submit").disabled = busy || !ready;
    $("chevron").textContent = more ? "..." : ">>>";
    command.placeholder = more ? "Continue, or press Enter to finish" : "Try a Python expression";
  }
  function restart(note) {
    child?.terminate();
    clearTimeout(watchdog);
    busy = ready = more = false;
    $("version").textContent = "Starting Python";
    if (note) add("note", note + "\n");
    update();
    const worker = new Worker("/worker.js");
    child = worker;
    const fail = (message) => {
      if (worker !== child) return;
      worker.terminate();
      clearTimeout(watchdog);
      ready = busy = false;
      update();
      $("dot").className = "error";
      $("version").textContent = "Restart Python";
      add("err", message + "\nUse Restart Python to retry.\n");
      reveal(true);
    };
    worker.onerror = (e) => fail(e.message || "Could not start Python.");
    worker.onmessage = ({ data }) => {
      if (child !== worker) return;
      if (data.type === "error") return fail(data.message);
      if (data.type === "ready") {
        ready = true;
        $("version").textContent = "Python " + data.version;
        add("note", "Python " + data.version + "  ·  Ready\n");
        update();
        return;
      }
      if (data.type !== "result" || !busy || !Array.isArray(data.chunks)) return;
      clearTimeout(watchdog);
      busy = false;
      more = !!data.more;
      for (const chunk of data.chunks) add(chunk.stream === "stderr" ? "err" : "stdout", String(chunk.text));
      $("elapsed").textContent = data.elapsed + " ms";
      if (lastMode === "file" && !data.chunks.length) add("note", "Finished without output.\n");
      update();
      if (lastMode === "console") command.focus();
    };
  }
  function send(mode, source, name) {
    if (busy || !ready) return;
    reveal(true);
    busy = true;
    lastMode = mode;
    if (mode === "console") add("entry", source, more ? "..." : ">>>");
    else if (mode === "file") add("entry", name, "▷");
    else add("entry", source, ">>>");
    update();
    child.postMessage({ mode, source, name });
    watchdog = setTimeout(() => restart("Execution stopped after 30 seconds. Python restarted."), 30000);
  }
  function submit() {
    if (!ready || busy) return;
    const value = command.value;
    if (value.trim() && history.at(-1) !== value) history.push(value);
    historyIndex = history.length;
    pending = "";
    command.value = "";
    send("console", value);
  }
  command.onkeydown = (event) => {
    if (event.isComposing) return;
    if (event.key === "Enter") {
      event.preventDefault();
      submit();
    }
    if (["ArrowUp", "ArrowDown"].includes(event.key)) {
      event.preventDefault();
      if (historyIndex === history.length) pending = command.value;
      historyIndex = Math.min(history.length, Math.max(0, historyIndex + (event.key === "ArrowUp" ? -1 : 1)));
      command.value = history[historyIndex] ?? pending;
    }
  };
  $("submit").onclick = submit;
  $("clear").onclick = () => {
    resetLog();
    command.focus();
  };
  $("restart").onclick = () => {
    resetLog();
    restart();
  };
  $("hide").onclick = () => reveal(false);
  $("terminal").onclick = () => reveal(panel.hidden, true);
  $("status").onclick = () => {
    if ($("dot").className === "error") restart();
    reveal(true, true);
  };
  $("invisible").onclick = () => {
    const key = "aria-pressed",
      b = $("invisible");
    b.setAttribute(key, b.getAttribute(key) !== "true");
    log.replaceChildren();
    raw.forEach(draw);
    log.scrollTop = log.scrollHeight;
  };
  $("run").onclick = () => (busy ? restart("Stopped. Python restarted.") : runFile());
  restart();
  return { send, update };
}
