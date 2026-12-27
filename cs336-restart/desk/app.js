import {
  createElement,
  PanelLeft,
  Layers,
  Check,
  Keyboard,
  Play,
  FilePlus2,
  PanelLeftClose,
  ChevronDown,
  BookOpen,
  Library,
  FileText,
  ArrowUpRight,
  Grid2X2,
  Search,
  SquareTerminal,
  PencilLine,
  ChevronLeft,
  ChevronRight,
  Terminal,
  Pilcrow,
  Trash2,
  RotateCcw,
  X,
  CornerDownLeft,
  FileCode2,
  Save,
  Square,
  Code2,
} from "lucide";
import { editor } from "./editor.js";
import { pythonConsole } from "./python.js";

const $ = (id) => document.getElementById(id);
const icons = {
  PanelLeft,
  Layers,
  Check,
  Keyboard,
  Play,
  FilePlus2,
  PanelLeftClose,
  ChevronDown,
  BookOpen,
  Library,
  FileText,
  ArrowUpRight,
  Grid2X2,
  Search,
  SquareTerminal,
  PencilLine,
  ChevronLeft,
  ChevronRight,
  Terminal,
  Pilcrow,
  Trash2,
  RotateCcw,
  X,
  CornerDownLeft,
  FileCode2,
  Save,
  Square,
  Code2,
};
const icon = (name) => createElement(icons[name], { "aria-hidden": "true" });
const span = (text) => Object.assign(document.createElement("span"), { textContent: text });
document.querySelectorAll("[data-icon]").forEach((el) => el.replaceWith(icon(el.dataset.icon)));
function button(title, action, ...contents) {
  const b = document.createElement("button");
  b.title = title;
  b.onclick = action;
  b.append(...contents);
  return b;
}
const unicode = [
  [
    "1a",
    "Code point zero",
    3,
    "What character does `chr(0)` return?",
    "Predict first. Evaluate it in the console, then write one sentence.",
  ],
  [
    "1b",
    "Representation",
    3,
    "How does the interpreter’s representation compare with printed output?",
    "Compare `repr` and `print` for the same character. Record the difference in one sentence.",
  ],
  [
    "1c",
    "Inside a string",
    4,
    "What do you observe when this character sits between two pieces of text?",
    "Try your own short string. Compare what is stored with what you see. Write one sentence.",
  ],
  [
    "2a",
    "UTF encodings",
    4,
    "Why train on UTF-8 bytes instead of UTF-16 or UTF-32?",
    "Compare the same text across the three encodings. Justify your choice in one or two sentences.",
  ],
  [
    "2b",
    "Decoder failure",
    5,
    "When does the handout’s byte-at-a-time decoder fail?",
    "Read the function on page 5. Supply a counterexample as bytes and explain the failure in one sentence.",
  ],
  [
    "2c",
    "Invalid bytes",
    5,
    "Can you find a two-byte sequence that is invalid UTF-8?",
    "Test your example with strict decoding. Give the bytes and a one-sentence explanation.",
  ],
];

const bpe = [
  [
    "1a",
    "First merge",
    6,
    "Which pair wins in `tap` × 1, `tag` × 1 and `lag` × 2?",
    "Practice · Each word is a separate pre-token. Count adjacent pairs, then predict the new number of positions.",
  ],
  [
    "1b",
    "Recount pairs",
    6,
    "Which two tokens merge next?",
    "Practice · Recount after the first merge. Starting from 256 byte entries, track vocabulary size and positions separately.",
  ],
  [
    "1c",
    "Ties and overlaps",
    6,
    "How do ties and overlapping pairs affect a merge?",
    "Practice · Use the worked example with two copies of tap. Break the tie after round two, then try `aaa`.",
  ],
  [
    "2a",
    "Train BPE",
    9,
    "Train a byte-level BPE tokenizer from scratch.",
    "Use the local Stanford starter for implementation and tests. Keep your observations here. Read pages 5–9 first.",
  ],
  [
    "3a",
    "TinyStories run",
    9,
    "What did the 10,000-entry TinyStories run cost?",
    "Save the vocabulary and merges. Report time, peak memory and the longest token. See pages 9–10.",
  ],
  [
    "3b",
    "TinyStories profile",
    10,
    "Where did the trainer spend the most time?",
    "Use evidence from a profile of your native Python run.",
  ],
  [
    "4a",
    "OpenWebText run",
    10,
    "What is the longest token in the 32,000-entry vocabulary?",
    "Save this vocabulary and its merges separately. Explain the token in the context of OpenWebText.",
  ],
  [
    "4b",
    "Compare vocabularies",
    10,
    "How do the two tokenizers differ?",
    "Compare examples from both vocabularies. Account for the differences in corpus and vocabulary size.",
  ],
];

const sections = [
  {
    label: "01 · Unicode",
    sheet: "01.md",
    code: "unicode.py",
    groups: ["unicode1", "unicode2"],
    items: unicode,
  },
  {
    label: "02 · BPE",
    sheet: "02.md",
    code: "pairs.py",
    groups: ["Practice", "train_bpe", "train_bpe_tinystories", "train_bpe_expts_owt"],
    items: bpe,
  },
];
const questions = sections.flatMap((section) =>
  section.items.map(([id, title, page, prompt, instruction]) => ({
    section,
    id,
    title,
    page,
    prompt,
    instruction,
    group: section.groups[Number(id[0]) - 1],
  })),
);
const sectionForFile = (name) => sections.find((s) => name === s.sheet || name === s.code);
const lastQuestion = new Map();

const compact = matchMedia("(max-width:800px)");
let question = 0,
  files = [],
  current,
  lastPython = "unicode.py",
  view,
  runner;
const docs = new Map();
function explore(show) {
  $("explorer").hidden = !show;
  $("explore").setAttribute("aria-expanded", show);
  $("shade").hidden = !(compact.matches && show);
}
function toggleTask(show) {
  $("task").hidden = !show;
  $("book").setAttribute("aria-pressed", show);
}
function inline(node, source) {
  node.replaceChildren();
  source.split("`").forEach((s, i) => {
    const el = document.createElement(i % 2 ? "code" : "span");
    el.textContent = s;
    node.append(el);
  });
}

const questionButtons = questions.map(({ section, id, title }, i) => {
  if (questions[i - 1]?.section !== section) {
    const heading = document.createElement("div");
    heading.className = "section";
    heading.append(icon("BookOpen"), section.label);
    $("questions").append(heading);
  }
  const item = button(
    title,
    () => {
      choose(i);
      if (compact.matches) explore(false);
    },
    span(id),
    title,
  );
  $("questions").append(item);
  return item;
});
async function choose(index, follow = true) {
  const previous = questions[question].section;
  question = index;
  const { section, id, group, page, prompt, instruction } = questions[index];
  lastQuestion.set(section, index);
  $("taskName").textContent = section.items === unicode ? group + "(" + id[1] + ")" : "BPE · " + id;
  $("page").href = "/handout.pdf#page=" + page;
  $("page").querySelector("span").textContent = "Page " + page;
  inline($("prompt"), prompt);
  inline($("instruction"), instruction);
  $("previous").disabled = index === 0;
  $("next").disabled = index === questions.length - 1;
  questionButtons.forEach((el, i) => el.setAttribute("aria-current", i === index));
  toggleTask(true);
  localStorage.setItem("desk-question", String(index));
  if (!follow || !current) return;
  if (previous !== section && current.name === previous.sheet) await open(section.sheet);
  else if (previous !== section && current.name === previous.code) await open(section.code);
  if (current.name === section.sheet) jumpToAnswer();
}
function jumpToAnswer() {
  const { group, id } = questions[question];
  ed.jump(group, id[1]);
}

async function request(route, body) {
  const headers = { "X-CS336-Desk": document.querySelector('meta[name="desk-client"]').content };
  const options = { headers };
  if (body)
    Object.assign(options, {
      method: "PUT",
      body: JSON.stringify(body),
      headers: { ...headers, "Content-Type": "application/json" },
    });
  const r = await fetch("/api/" + route, options);
  const payload = await r.json();
  if (!r.ok) throw Object.assign(Error(payload.error), { status: r.status });
  return payload;
}
function cursor(state) {
  const head = state.selection.main.head,
    line = state.doc.lineAt(head);
  $("position").textContent = "Ln " + line.number + ", Col " + (head - line.from + 1);
}
function dirty(doc) {
  return doc.state.doc.toString() !== doc.saved;
}
function paintSave(doc) {
  if (!doc) return;
  const changed = dirty(doc);
  doc.close.dataset.dirty = changed || doc.writing ? "true" : "false";
  if (current !== doc) return;
  $("saveText").textContent = doc.error ? "Unsaved" : doc.writing ? "Saving…" : changed ? "Save" : "Saved";
  $("save").classList.toggle("dirty", !!doc.error || changed);
  $("save")
    .querySelector("svg")
    .replaceWith(icon(changed || doc.writing ? "Save" : "Check"));
  $("warning").hidden = !doc.error;
  $("warning").querySelector("span").textContent = doc.error?.message || "";
  $("copy").hidden = doc.error?.status !== 409;
}
async function save(doc = current) {
  if (!doc) return false;
  clearTimeout(doc.timer);
  if (doc.writing) return doc.writing;
  doc.error = null;
  if (!dirty(doc)) {
    paintSave(doc);
    return true;
  }
  doc.writing = (async () => {
    try {
      while (dirty(doc)) {
        const text = doc.state.doc.toString();
        const saved = await request("file", { name: doc.name, text, version: doc.version });
        doc.saved = text;
        doc.version = saved.version;
      }
      return true;
    } catch (e) {
      doc.error = e;
      return false;
    } finally {
      doc.writing = null;
      paintSave(doc);
    }
  })();
  paintSave(doc);
  return doc.writing;
}
const ed = editor({
  cursor,
  change(state) {
    const doc = current;
    doc.state = state;
    paintSave(doc);
    clearTimeout(doc.timer);
    if (!doc.error) doc.timer = setTimeout(() => save(doc), 500);
  },
});
view = ed.view;

function fileIcon(name) {
  const svg = icon(name.endsWith(".py") ? "FileCode2" : "FileText");
  svg.classList.add(name.split(".").pop());
  return svg;
}
function paintFiles() {
  localStorage.setItem(
    "desk-tabs",
    JSON.stringify({ tabs: [...docs.keys()], active: current?.name, lastPython }),
  );
  $("files").replaceChildren(
    ...files.map((name) => {
      const item = button(name, () => open(name), fileIcon(name), span(name));
      item.setAttribute("aria-current", name === current?.name);
      return item;
    }),
  );
  for (const doc of docs.values()) {
    doc.tab.setAttribute("aria-current", doc === current);
    doc.close.disabled = docs.size === 1;
  }
}
async function close(doc) {
  if (docs.size === 1 || !(await save(doc))) return;
  docs.delete(doc.name);
  doc.tab.remove();
  if (doc === current) activate([...docs.values()].at(-1));
  else paintFiles();
}
function activate(doc) {
  if (current) {
    current.scrollY = view.scrollDOM.scrollTop;
    current.state = view.state;
    if (!current.error) save(current);
  }
  current = doc;
  ed.show(doc);
  if (doc.name.endsWith(".py")) lastPython = doc.name;
  const section = sectionForFile(doc.name);
  if (section && questions[question].section !== section) {
    choose(lastQuestion.get(section) ?? questions.findIndex((q) => q.section === section), false);
  }
  const answering = doc.name === section?.sheet;
  $("answer").querySelector("span").textContent = answering ? "Code" : "Answer";
  $("answer")
    .querySelector("svg")
    .replaceWith(icon(answering ? "Code2" : "PencilLine"));
  $("language").textContent = { py: "Python", txt: "Text", md: "Markdown" }[doc.name.split(".").pop()];
  document.title = doc.name + " · CS336 Desk";
  paintFiles();
  paintSave(doc);
  runner?.update();
  doc.tab.scrollIntoView({ block: "nearest", inline: "nearest" });
  if (compact.matches) explore(false);
  view.focus();
}
new ResizeObserver(() => current?.tab.scrollIntoView({ block: "nearest", inline: "nearest" })).observe(
  $("tabs"),
);
async function open(name, focus = true) {
  let doc = docs.get(name);
  if (!doc) {
    const loaded = await request("file?name=" + encodeURIComponent(name));
    doc = docs.get(name);
    if (!doc) {
      doc = {
        name,
        saved: loaded.text,
        version: loaded.version,
        scrollY: 0,
        state: ed.state(loaded.text, name),
      };
      doc.tab = document.createElement("div");
      doc.tab.className = "tab";
      doc.close = button("Close " + name, () => close(doc), icon("X"));
      doc.close.setAttribute("aria-label", "Close " + name);
      doc.close.className = "close";
      doc.tab.append(
        button(name, () => activate(doc), fileIcon(name), span(name)),
        doc.close,
      );
      docs.set(name, doc);
      $("tabs").append(doc.tab);
    }
  }
  if (focus) activate(doc);
  return doc;
}
function runFile() {
  if (!current?.name.endsWith(".py")) return;
  save(current);
  runner.send("file", view.state.doc.toString(), current.name);
}
function create(copy = false) {
  $("invalid").classList.remove("error");
  $("invalid").textContent = "Use letters, numbers, hyphens or underscores and .py, .md or .txt.";
  $("filename").value = copy ? current.name.replace(".", "-copy.") : "";
  $("create").showModal();
  $("filename").focus();
  $("new-file").onsubmit = async (e) => {
    e.preventDefault();
    let name = $("filename").value.trim();
    if (!name.includes(".")) name += ".py";
    try {
      if (!/^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.(py|md|txt)$/.test(name))
        throw Error("Choose a simple .py, .txt or .md filename.");
      const text = copy ? view.state.doc.toString() : "";
      await request("file", { name, text, version: null });
      if (copy) {
        const old = current;
        clearTimeout(old.timer);
        old.saved = text;
        old.error = null;
        docs.delete(old.name);
        old.tab.remove();
      }
      files = (await request("files")).names;
      $("create").close();
      await open(name);
    } catch (e) {
      $("invalid").textContent = e.message;
      $("invalid").classList.add("error");
    }
  };
}

$("explore").onclick = () => explore($("explorer").hidden);
$("dismiss").onclick = $("shade").onclick = () => explore(false);
compact.onchange = () => explore(!compact.matches);
$("book").onclick = () => toggleTask($("task").hidden);
$("taskIndex").onclick = () => {
  explore(true);
  questionButtons[question].focus();
};
$("previous").onclick = () => choose(question - 1);
$("next").onclick = () => choose(question + 1);
$("folder").onclick = () => {
  $("files").hidden = !$("files").hidden;
  $("folder").setAttribute("aria-expanded", !$("files").hidden);
};
$("search").onclick = () => ed.find();
$("answer").onclick = async () => {
  const { sheet, code } = questions[question].section;
  if (current?.name === sheet) return open(sectionForFile(lastPython) ? code : lastPython);
  await open(sheet);
  jumpToAnswer();
};
$("new").onclick = () => create();
$("copy").onclick = () => create(true);
$("cancel").onclick = () => $("create").close();
$("shortcuts").onclick = () => $("help").showModal();
$("save").onclick = $("retry").onclick = () => save();
window.addEventListener("beforeunload", (e) => {
  if ([...docs.values()].some((d) => dirty(d) || d.writing)) {
    e.preventDefault();
    e.returnValue = "";
  }
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) save();
});
document.addEventListener(
  "keydown",
  (e) => {
    if (e.isComposing || document.querySelector("dialog[open]")) return;
    const mod = e.metaKey || e.ctrlKey,
      key = e.key.toLowerCase();
    if (mod && key === "s") save();
    else if (mod && key === "f") ed.find();
    else if (mod && key === "b") explore($("explorer").hidden);
    else if (e.ctrlKey && key === "`") $("terminal").click();
    else if (mod && key === "enter") runFile();
    else if (e.shiftKey && key === "enter" && view.hasFocus && current?.name.endsWith(".py"))
      runner.send("selection", ed.currentLine());
    else if (key === "escape" && compact.matches && !$("explorer").hidden) explore(false);
    else return;
    e.preventDefault();
    e.stopPropagation();
  },
  true,
);
async function start() {
  explore(!compact.matches);
  const last = Number(localStorage.getItem("desk-question"));
  choose(questions[last] ? last : 0);
  runner = pythonConsole({ icon, runFile, current: () => current });
  files = (await request("files")).names;
  let previous;
  try {
    previous = JSON.parse(localStorage.getItem("desk-tabs"));
  } catch {}
  const tabs = previous?.tabs?.filter((name) => files.includes(name));
  if (files.includes(previous?.lastPython)) lastPython = previous.lastPython;
  for (const name of tabs?.length ? tabs : ["unicode.py", "01.md"]) await open(name, false);
  activate(docs.get(previous?.active) || docs.values().next().value);
  if (current.name === questions[question].section.sheet) jumpToAnswer();
}
start().catch((e) => {
  $("warning").hidden = false;
  $("warning").querySelector("span").textContent = "Could not open workspace. " + e.message;
  $("retry").onclick = () => location.reload();
});
