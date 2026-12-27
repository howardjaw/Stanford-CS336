import { createServer } from "node:http";
import { createHash, randomUUID } from "node:crypto";
import {
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  renameSync,
  writeFileSync,
} from "node:fs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { join, resolve } from "node:path";
import { build } from "esbuild";

const desk = fileURLToPath(new URL(".", import.meta.url));
const base = resolve(desk, "..");
const fileName = /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\.(py|md|txt)$/;
const maxBytes = 1024 * 1024;
const sha = (text) => createHash("sha256").update(text).digest("hex");
const fail = (status, message) => {
  throw Object.assign(new Error(message), { status });
};

export function workspace(dir) {
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const check = () => {
    if (!lstatSync(dir).isDirectory() || !lstatSync(resolve(dir, "..")).isDirectory())
      fail(403, "Workspace path must be a local directory.");
  };
  function read(name) {
    check();
    if (!fileName.test(name)) fail(400, "Choose a simple .py, .txt or .md filename.");
    const path = join(dir, name);
    const stat = lstatSync(path, { throwIfNoEntry: false });
    if (!stat) return null;
    if (!stat.isFile() || stat.nlink !== 1) fail(403, "Linked files cannot be opened.");
    if (stat.size > maxBytes) fail(413, "File exceeds the 1 MiB limit.");
    const text = readFileSync(path, "utf8");
    return { name, text, version: sha(text) };
  }
  function save(name, text, version) {
    if (typeof text !== "string" || typeof name !== "string") fail(400, "Invalid document.");
    if (Buffer.byteLength(text) > maxBytes) fail(413, "File exceeds the 1 MiB limit.");
    const old = read(name);
    if (version === null && old) fail(409, "That name is already in use.");
    if (version !== null && (!old || old.version !== version)) fail(409, "File changed on disk.");
    const path = join(dir, name);
    const temp = join(dir, "." + randomUUID());
    writeFileSync(temp, text, { flag: "wx", mode: 0o600 });
    renameSync(temp, path);
    return { name, version: sha(text) };
  }
  function list() {
    check();
    return readdirSync(dir, { withFileTypes: true })
      .filter((f) => f.isFile() && fileName.test(f.name))
      .map((f) => f.name)
      .sort();
  }
  return { list, read, save };
}

export async function makeServer({ port, dir = join(base, "work", "answers"), seed = true }) {
  const files = workspace(dir);
  if (seed) {
    for (const name of ["01.md", "02.md"]) {
      if (files.read(name)) continue;
      const sheet = readFileSync(join(base, "homework", name), "utf8").replaceAll(
        "](../lessons/",
        "](../../lessons/",
      );
      files.save(name, sheet, null);
    }
    if (!files.read("pairs.py")) files.save("pairs.py", "", null);
    if (!files.read("unicode.py"))
      files.save(
        "unicode.py",
        '# Warm-up from Lecture 1\nmessage = "go🚀go"\nprint(message)\nprint(len(message))\n\n# Your Unicode experiments\n\n',
        null,
      );
  }
  const origin = "http://127.0.0.1:" + port;
  const clientKey = randomUUID();
  const bundle = await build({
    entryPoints: [join(desk, "app.js")],
    bundle: true,
    write: false,
    format: "esm",
    platform: "browser",
    minify: true,
  });
  const routes = new Map();
  function asset(url, file, contentType) {
    routes.set(url, { file, contentType });
  }
  asset("/", join(desk, "index.html"), "text/html; charset=utf-8");
  asset("/style.css", join(desk, "style.css"), "text/css");
  asset("/worker.js", join(desk, "worker.js"), "text/javascript");
  routes.set("/app.js", { data: bundle.outputFiles[0].contents, contentType: "text/javascript" });
  const modules = join(desk, "node_modules");
  for (const font of ["inter", "jetbrains-mono"]) {
    asset(
      "/" + font + ".woff2",
      join(modules, "@fontsource-variable", font, "files", font + "-latin-wght-normal.woff2"),
      "font/woff2",
    );
  }
  for (const [file, mime] of Object.entries({
    "pyodide.js": "text/javascript",
    "pyodide.asm.js": "text/javascript",
    "pyodide.asm.wasm": "application/wasm",
    "python_stdlib.zip": "application/zip",
    "pyodide-lock.json": "application/json",
  }))
    asset("/python/" + file, join(modules, "pyodide", file), mime);
  const handout = join(base, "work", "assignment1-basics", "cs336_assignment1_basics.pdf");
  if (existsSync(handout)) asset("/handout.pdf", handout, "application/pdf");
  asset("/attention", join(base, "lessons", "attention-lab.html"), "text/html; charset=utf-8");
  return createServer(async (req, res) => {
    const json = (status, value) => {
      res.writeHead(status, {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
      });
      res.end(JSON.stringify(value));
    };
    try {
      if (req.headers.host !== origin.slice(7) || (req.headers.origin && req.headers.origin !== origin))
        fail(403, "Local requests only.");
      res.setHeader("X-Content-Type-Options", "nosniff");
      res.setHeader("Referrer-Policy", "no-referrer");
      res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
      const url = new URL(req.url, origin);
      if (url.origin !== origin) fail(403, "Local requests only.");
      const route = url.pathname;
      const isWorker = route === "/worker.js";
      const script = isWorker
        ? "'self' 'unsafe-eval' 'wasm-unsafe-eval'"
        : route === "/attention"
          ? "'self' 'unsafe-inline'"
          : "'self'";
      if (route !== "/handout.pdf")
        res.setHeader(
          "Content-Security-Policy",
          "default-src 'self'; script-src " +
            script +
            "; connect-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'none'",
        );
      if (route.startsWith("/api/")) {
        if (
          req.headers["x-cs336-desk"] !== clientKey ||
          (req.headers["sec-fetch-site"] && req.headers["sec-fetch-site"] !== "same-origin")
        )
          fail(403, "Reopen CS336 Desk to connect.");
        if (route === "/api/files" && req.method === "GET") return json(200, { names: files.list() });
        if (route === "/api/file" && req.method === "GET")
          return json(200, files.read(url.searchParams.get("name") || "") || fail(404, "File not found."));
        if (route === "/api/file" && req.method === "PUT") {
          if (req.headers.origin !== origin || req.headers["content-type"] !== "application/json")
            fail(403, "Invalid save request.");
          const data = [];
          let size = 0;
          for await (const chunk of req) {
            size += chunk.length;
            if (size > 6 * maxBytes + 1024) fail(413, "Request too large.");
            data.push(chunk);
          }
          const { name, text, version } = JSON.parse(Buffer.concat(data).toString("utf8")) || {};
          return json(200, files.save(name, text, version));
        }
        fail(404, "Unknown route.");
      }
      if (req.method !== "GET" && req.method !== "HEAD") fail(405, "Use GET.");
      if (route === "/") {
        // Only a top-level document gets the file API key. Python workers cannot fetch it.
        if (req.headers["sec-fetch-dest"] !== "document") fail(403, "Open the editor directly.");
        const document = readFileSync(routes.get(route).file, "utf8").replace("DESK_CLIENT_KEY", clientKey);
        res.writeHead(200, { "Content-Type": "text/html; charset=utf-8", "Cache-Control": "no-store" });
        return res.end(document);
      }
      if (route === "/handout.pdf" && !routes.has(route)) {
        res.writeHead(302, {
          Location:
            "https://github.com/stanford-cs336/assignment1-basics/blob/a158843b20107949f1a8d7df1b05cd33b9166712/cs336_assignment1_basics.pdf",
        });
        return res.end();
      }
      const item = routes.get(route);
      if (!item) fail(404, "File not found.");
      const body = item.data || readFileSync(item.file);
      res.writeHead(200, {
        "Content-Type": item.contentType,
        "Content-Length": body.length,
        "Cache-Control": route.startsWith("/python/") ? "private, max-age=3600" : "no-cache",
      });
      res.end(body);
    } catch (e) {
      const code = e.status || (e instanceof SyntaxError ? 400 : 500);
      json(code, { error: e.status ? e.message : "Could not process that request." });
    }
  });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const port = Number(process.env.PORT || 6336);
  const server = await makeServer({ port });
  server.listen(port, "127.0.0.1", () => console.log("CS336 Desk  http://127.0.0.1:" + port));
}
