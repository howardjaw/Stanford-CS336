import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { once } from "node:events";
import { createServer } from "node:net";
import { workspace, makeServer } from "./server.mjs";

function temp(t) {
  const dir = mkdtempSync(join(tmpdir(), "cs336-test-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}
test("create, save and reopen Unicode text without losing another editor's changes", (t) => {
  const files = workspace(temp(t));
  const name = "unicode.py";
  const body = "# go🚀go\n";
  const first = files.save(name, body, null);
  assert.deepEqual(files.read(name), { ...first, text: body });
  assert.throws(() => files.save(name, "duplicate", null), { status: 409 });
  files.save(name, "new draft", first.version);
  assert.throws(() => files.save(name, "stale draft", first.version), { status: 409 });
  assert.equal(files.read(name).text, "new draft");
  assert.deepEqual(files.list(), [name]);
});
test("workspace bounds and link handling", (t) => {
  const dir = temp(t),
    file = join(dir, "keep.md");
  writeFileSync(file, "keep");
  const files = workspace(join(dir, "answers"));
  symlinkSync(file, join(dir, "answers", "link.md"));
  assert.throws(() => files.read("link.md"), { status: 403 });
  for (const bad of ["../keep.md", "foo/keep.md", ".env", "a.sh", "read.py/..", "", "/tmp/name.txt"])
    assert.throws(() => files.save(bad, "overwrite", null), { status: 400 });
  assert.throws(() => files.save("big.txt", "a".repeat(1024 * 1024 + 1), null), { status: 413 });
  assert.equal(readFileSync(file, "utf8"), "keep");
});
test("local launch preserves drafts, serves Python, and limits file API calls", async (t) => {
  const dir = temp(t),
    path = join(dir, "01.md");
  writeFileSync(path, "existing draft");
  const probe = createServer().listen(0, "127.0.0.1");
  await once(probe, "listening");
  const { port } = probe.address();
  await new Promise((resolve) => probe.close(resolve));
  const server = await makeServer({ dir, port });
  server.listen(port, "127.0.0.1");
  await once(server, "listening");
  t.after(() => server.close());
  const origin = "http://127.0.0.1:" + port;
  const get = (url, headers) => fetch(origin + url, { headers });
  assert.equal((await get("/api/files")).status, 403);
  assert.equal((await get("/", { "sec-fetch-dest": "empty" })).status, 403);
  const html = await (await get("/", { "sec-fetch-dest": "document" })).text();
  const key = html.match(/name="desk-client" content="([^"]+)"/)[1];
  const headers = { "X-CS336-Desk": key };
  assert.equal((await get("/api/files", { ...headers, origin: "https://example.org" })).status, 403);
  assert.equal((await get("/server.mjs")).status, 404);
  assert.equal((await get("/python/pyodide.asm.wasm")).headers.get("content-type"), "application/wasm");
  assert.deepEqual((await (await get("/api/files", headers)).json()).names, [
    "01.md",
    "02.md",
    "pairs.py",
    "unicode.py",
  ]);
  const second = await (await get("/api/file?name=02.md", headers)).json();
  assert.match(second.text, /### Practice/);
  assert.match(second.text, /### train_bpe_expts_owt/);
  assert.match(second.text, /\.\.\/\.\.\/lessons\/01-basics.md#02-learning-a-vocabulary/);
  const doc = await (await get("/api/file?name=01.md", headers)).json();
  assert.equal(doc.text, "existing draft");
  const put = () =>
    fetch(origin + "/api/file", {
      method: "PUT",
      headers: { ...headers, origin, "content-type": "application/json" },
      body: JSON.stringify({ ...doc, text: "new draft" }),
    });
  assert.equal((await put()).status, 200);
  assert.equal((await put()).status, 409);
  assert.equal(readFileSync(path, "utf8"), "new draft");
});
test("reopening Desk preserves both BPE drafts", async (t) => {
  const dir = temp(t);
  const files = workspace(dir);
  files.save("02.md", "My prediction", null);
  files.save("pairs.py", "# My scratch work", null);
  await makeServer({ dir, port: 6336 });
  assert.equal(files.read("02.md").text, "My prediction");
  assert.equal(files.read("pairs.py").text, "# My scratch work");
});
