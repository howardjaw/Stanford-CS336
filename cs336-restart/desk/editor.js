import { basicSetup } from "codemirror";
import { EditorView, keymap, lineNumbers } from "@codemirror/view";
import { EditorState } from "@codemirror/state";
import { HighlightStyle, indentUnit, syntaxHighlighting } from "@codemirror/language";
import { indentWithTab } from "@codemirror/commands";
import { openSearchPanel } from "@codemirror/search";
import { python } from "@codemirror/lang-python";
import { markdown } from "@codemirror/lang-markdown";
import { tags as t } from "@lezer/highlight";

const colors = HighlightStyle.define([
  { tag: t.keyword, color: "#c7a0fb" },
  { tag: t.standard(t.variableName), color: "#9cbffc" },
  { tag: [t.function(t.variableName), t.function(t.propertyName)], color: "#93c6ff" },
  { tag: [t.name, t.variableName], color: "#dfebfb" },
  { tag: t.comment, color: "#91a0b5", fontStyle: "italic" },
  { tag: [t.string, t.special(t.string)], color: "#a7e5c1" },
  { tag: [t.number, t.bool, t.escape], color: "#f6c08c" },
  { tag: [t.operator, t.punctuation, t.bracket], color: "#adc4e7" },
  { tag: t.heading, color: "#8fbdff", fontWeight: "bold" },
  { tag: t.strong, fontWeight: "bold", color: "#f2d9ae" },
  { tag: t.link, color: "#97d9e6" },
  { tag: t.monospace, color: "#a6e5c8" },
]);

function selectableLineNumbers() {
  let start, last;
  function select(view, line) {
    last = line.from;
    const from = Math.min(start.from, line.from);
    // Include the line break when present so cutting removes the entire line.
    const to = Math.min(view.state.doc.length, Math.max(start.to, line.to) + 1);
    const selection = line.from <= start.from ? { anchor: to, head: from } : { anchor: from, head: to };
    view.dispatch({ selection, userEvent: "select.pointer" });
    return true;
  }
  return lineNumbers({
    domEventHandlers: {
      pointerdown(view, line, event) {
        if (event.button !== 0 || !event.isPrimary || event.target === event.currentTarget) return false;
        event.currentTarget.setPointerCapture(event.pointerId);
        start = line;
        view.focus();
        return select(view, line);
      },
      pointermove(view, line, event) {
        if (!start || line.from === last || !event.currentTarget.hasPointerCapture(event.pointerId))
          return false;
        return select(view, line);
      },
      lostpointercapture() {
        start = null;
      },
    },
  });
}

export function editor({ change, cursor }) {
  function state(text, name) {
    const mode = name.endsWith(".py") ? python() : name.endsWith(".md") ? markdown() : [];
    return EditorState.create({
      doc: text,
      extensions: [
        basicSetup,
        selectableLineNumbers(),
        mode,
        syntaxHighlighting(colors),
        EditorView.theme({}, { dark: true }),
        EditorView.lineWrapping,
        EditorState.tabSize.of(4),
        indentUnit.of("    "),
        keymap.of([indentWithTab]),
        EditorView.contentAttributes.of({
          "aria-label": "Code editor",
          autocapitalize: "off",
          spellcheck: "false",
        }),
        EditorView.updateListener.of((update) => {
          if (update.docChanged) change(update.state);
          if (update.selectionSet || update.docChanged) cursor(update.state);
        }),
      ],
    });
  }
  const view = new EditorView({ parent: document.getElementById("editor"), state: state("", "") });
  return {
    state,
    view,
    show(doc) {
      view.setState(doc.state);
      view.scrollDOM.scrollTop = doc.scrollY;
      cursor(doc.state);
    },
    find() {
      openSearchPanel(view);
    },
    currentLine() {
      const {
        doc,
        selection: { main },
      } = view.state;
      return main.empty ? doc.lineAt(main.from).text.trim() : doc.sliceString(main.from, main.to);
    },
    jump(group, letter) {
      const doc = view.state.doc;
      const text = doc.toString();
      const section = text.indexOf("### " + group);
      let index = section < 0 ? -1 : text.indexOf("- **" + letter + ".**", section);
      if (index < 0) index = section < 0 ? doc.length : section;
      const line = doc.lineAt(index);
      const after = doc.line(Math.min(doc.lines, line.number + 2));
      const target = after.text.startsWith("> ") ? after : line;
      const anchor = target.text === "> _Write here_" ? target.from + 2 : target.to;
      view.dispatch({
        selection: { anchor, head: target.to },
        effects: EditorView.scrollIntoView(target.from, { y: "center" }),
      });
      view.focus();
    },
  };
}
