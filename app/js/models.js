// Loading the models and running them with ONNX Runtime Web.
//
// The two neural networks are .onnx files exported from PyTorch by
// tynys/export.py. Each one takes raw audio [n, 8000] (n clips of 0.5 s at
// 16 kHz) and returns one logit per clip. The spectrogram is computed INSIDE
// the model, so the phone and Python cannot disagree about it.
//
// `ort` is the global object created by vendor/ort/ort.wasm.min.js.

const MAX_BATCH = 64;   // the batch size the ONNX models were exported with

async function fetchJson(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

/** Loads config, both regressions and both neural networks. */
export async function loadModels(base = "models/") {
  const cfg = await fetchJson(base + "pipeline_config.json");
  const [fusion, audioOnly] = await Promise.all([
    fetchJson(base + cfg.fusion),
    fetchJson(base + cfg.audio_only),
  ]);

  const ort = globalThis.ort;
  if (!ort) throw new Error("ONNX Runtime did not load");
  ort.env.wasm.wasmPaths = new URL("vendor/ort/", document.baseURI).href;
  // Several threads would need special server headers (cross-origin
  // isolation) that GitHub Pages cannot send; one thread is fast enough:
  // 10 clips take well under a second.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const options = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
  const [detector, tb] = await Promise.all([
    ort.InferenceSession.create(base + cfg.detector.file, options),
    ort.InferenceSession.create(base + cfg.tb_model.file, options),
  ]);
  const sessions = { detector, tb };

  /** Run model `name` on n clips packed in one Float32Array; returns n logits. */
  async function runModel(name, clips, n) {
    const L = cfg.signal.CLIP_SAMPLES;
    const session = sessions[name];
    const logits = new Float32Array(n);
    for (let start = 0; start < n; start += MAX_BATCH) {
      const m = Math.min(MAX_BATCH, n - start);
      const input = new ort.Tensor("float32", clips.slice(start * L, (start + m) * L), [m, L]);
      const output = await session.run({ [session.inputNames[0]]: input });
      logits.set(output[session.outputNames[0]].data, start);   // shape [m, 1]
    }
    return logits;
  }

  const note = String(cfg.note || "");
  return {
    cfg,
    fusion,
    audioOnly,
    runModel,
    isDemo: /SYNTHETIC|DEMO/i.test(note),
  };
}
