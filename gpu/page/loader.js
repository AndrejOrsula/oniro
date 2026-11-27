// External replacement for Trunk's inline loader; see each page's Trunk.toml.
// Initializes wasm-bindgen, exposes its bindings, and fires TrunkApplicationStarted.
// Report startup failures unless the panic hook already filled the notice; rethrow for the console.
try {
  const tag = document.querySelector("script[data-oniro-js][data-oniro-wasm]");
  if (!tag) {
    throw new Error("oniro loader: the script tag naming the WebAssembly build is missing");
  }
  const jsUrl = new URL(tag.dataset.oniroJs, document.baseURI).href;
  const wasmUrl = new URL(tag.dataset.oniroWasm, document.baseURI).href;
  const bindings = await import(jsUrl);
  const wasm = await bindings.default({ module_or_path: wasmUrl });
  window.wasmBindings = bindings;
  dispatchEvent(new CustomEvent("TrunkApplicationStarted", { detail: { wasm } }));
} catch (error) {
  const notice = document.getElementById("wasm-panic");
  if (notice?.hidden) {
    notice.textContent =
      "The demo could not start. Reload to try again.\n\n" +
      error;
    notice.hidden = false;
  }
  throw error;
}
