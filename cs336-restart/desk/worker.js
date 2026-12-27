// The interpreter and its in-memory filesystem live in this worker only.
let runtime,
  repl,
  failed = false;
let chunks = [],
  length = 0,
  capped = false;
const limit = 65536;
const send = (type, data = {}) => postMessage({ type, ...data });
function capture(stream) {
  const decoder = new TextDecoder();
  return {
    write(bytes) {
      if (stream === "stderr") failed = true;
      if (length < limit) {
        const text = decoder.decode(bytes, { stream: true });
        const part = text.slice(0, limit - length);
        if (chunks.length >= 1024) capped = true;
        else if (chunks.at(-1)?.stream === stream) chunks.at(-1).text += part;
        else chunks.push({ stream, text: part });
        length += text.length;
        if (length > limit) capped = true;
      } else capped = true;
      return bytes.byteLength;
    },
  };
}

async function boot() {
  importScripts("/python/pyodide.js");
  runtime = await loadPyodide({ indexURL: location.origin + "/python/", stdin: () => undefined });
  runtime.setStdout(capture("stdout"));
  runtime.setStderr(capture("stderr"));
  // Use CPython's display hook for bare expressions and standard interactive prompts.
  runtime.runPython(`
import code as _code, sys as _sys

class _Session(_code.InteractiveConsole):
    def __init__(self):
        super().__init__({"__name__": "__main__"}, filename="<console>")

    def run_file(self, name, source):
        self.locals["__file__"] = name
        try:
            self.runcode(compile(source, name, "exec"))
        except (SyntaxError, OverflowError, ValueError):
            self.showsyntaxerror(name)
        except SystemExit as err:
            if err.code:
                self.write(str(err) + "\\n")

    def line(self, source):
        try:
            return self.push(source)
        except SystemExit:
            self.resetbuffer()
            return False

def _flush():
    _sys.stdout.flush()
    _sys.stderr.flush()
`);
  repl = runtime.runPython("_Session()");
  send("ready", { version: runtime.runPython("_sys.version.split()[0]") });
}

onmessage = ({ data }) => {
  const start = performance.now();
  chunks = [];
  length = 0;
  capped = false;
  failed = false;
  let more = false;
  try {
    if (data.mode === "file") {
      repl.destroy();
      repl = runtime.runPython("_Session()");
      repl.run_file(data.name, data.source);
    } else if (data.mode === "selection") {
      repl.resetbuffer();
      more = repl.runsource(
        data.source,
        "<selection>",
        data.source.trim().includes("\n") ? "exec" : "single",
      );
      if (more) {
        repl.resetbuffer();
        throw Error("Select a complete statement or a full block.");
      }
    } else {
      for (const line of data.source.split("\n")) more = repl.line(line);
    }
    runtime.runPython("_flush()");
  } catch (e) {
    failed = true;
    more = false;
    chunks.push({ stream: "stderr", text: String(e.message).slice(0, 4000) + "\n" });
  }
  if (capped) chunks.push({ stream: "stderr", text: "\nOutput limited to 64 KiB.\n" });
  send("result", { chunks, failed, more, elapsed: Math.round(performance.now() - start) });
};
boot().catch((e) => send("error", { message: String(e.message) }));
