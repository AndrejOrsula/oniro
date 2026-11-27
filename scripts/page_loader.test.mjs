// Drives the shared page loader against a stubbed document, because a rejected WebAssembly start
// leaves a blank page unless the loader itself reports it. Each case imports a fresh module
// instance, since the loader runs at import.
import assert from "node:assert/strict";
import { test } from "node:test";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const LOADER = pathToFileURL(
  join(dirname(fileURLToPath(import.meta.url)), "../crates/oniro_web_ui/page/loader.js"),
).href;
const module = (source) => `data:text/javascript,${encodeURIComponent(source)}`;
let instance = 0;

async function runLoader({ glue, notice = { hidden: true, textContent: "" }, tagged = true }) {
  const events = [];
  globalThis.window = {};
  globalThis.dispatchEvent = (event) => events.push(event);
  globalThis.document = {
    baseURI: "https://example.test/oniro/",
    getElementById: (id) => (id === "wasm-panic" ? notice : null),
    querySelector: () =>
      tagged ? { dataset: { oniroJs: module(glue), oniroWasm: "./app_bg.wasm" } } : null,
  };
  instance += 1;
  const outcome = await import(`${LOADER}?case=${instance}`).then(
    () => null,
    (error) => error,
  );
  return { error: outcome, events, notice, bindings: globalThis.window.wasmBindings };
}

test("a started build exposes its bindings, fires the event and shows no notice", async () => {
  const { error, events, notice, bindings } = await runLoader({
    glue: "export default async ({ module_or_path }) => ({ path: module_or_path });",
  });
  assert.equal(error, null);
  assert.equal(typeof bindings.default, "function");
  assert.deepEqual(
    events.map((event) => [event.type, event.detail.wasm.path]),
    [["TrunkApplicationStarted", "https://example.test/oniro/app_bg.wasm"]],
  );
  assert.equal(notice.hidden, true);
});

test("a rejected start shows the visitor why and still reaches the console", async () => {
  const { error, events, notice } = await runLoader({
    glue: 'export default async () => { throw new Error("wasm refused"); };',
  });
  assert.match(error.message, /wasm refused/);
  assert.deepEqual(events, []);
  assert.equal(notice.hidden, false);
  assert.match(notice.textContent, /could not start/);
  assert.match(notice.textContent, /wasm refused/);
});

test("a glue file that fails to import is reported the same way", async () => {
  const { error, notice } = await runLoader({ glue: "this is not javascript" });
  assert.ok(error instanceof SyntaxError);
  assert.equal(notice.hidden, false);
  assert.match(notice.textContent, /could not start/);
});

test("a missing build tag is reported the same way", async () => {
  const { error, notice } = await runLoader({ glue: "", tagged: false });
  assert.match(error.message, /script tag naming the WebAssembly build is missing/);
  assert.equal(notice.hidden, false);
  assert.match(notice.textContent, /script tag/);
});

test("a notice the panic hook already showed keeps its message", async () => {
  const notice = { hidden: false, textContent: "The demo stopped after an internal error" };
  const { error } = await runLoader({
    glue: 'export default async () => { throw new Error("unreachable executed"); };',
    notice,
  });
  assert.match(error.message, /unreachable executed/);
  assert.equal(notice.textContent, "The demo stopped after an internal error");
});
