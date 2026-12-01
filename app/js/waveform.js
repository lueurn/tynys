// Drawing the recording and the sound events on a <canvas>.
//
// Each detected sound is shown as the 0.5 s window that the neural networks
// actually see: coloured if the cough detector accepted it, grey if it was
// ignored. The numbers match the rows of the events table.

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

/**
 * @param {HTMLCanvasElement} canvas
 * @param {Float32Array} x            16 kHz samples
 * @param {number[]} onsets           onset sample of every event
 * @param {Set<number>} accepted      indices of events accepted as coughs
 * @param {object} signal             cfg.signal (CLIP_SAMPLES, PRE_ROLL_SAMPLES)
 */
export function drawWaveform(canvas, x, onsets, accepted, signal) {
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 320;
  const height = canvas.clientHeight || 120;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const g = canvas.getContext("2d");
  g.scale(dpr, dpr);
  g.clearRect(0, 0, width, height);

  const ink = cssVar("--text-secondary", "#666666");
  const cough = cssVar("--series-1", "#257de0");
  const other = cssVar("--muted-fill", "#c2c2c2");
  const baseline = cssVar("--baseline", "#c2c2c2");
  const textInk = cssVar("--text-primary", "#191919");
  const n = x.length;
  if (n === 0) return;
  const toX = (sample) => (sample / n) * width;
  const top = 18;                       // room for the event numbers
  const mid = top + (height - top) / 2;
  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(x[i]));
  const amp = ((height - top) / 2 - 2) / Math.max(peak, 0.01);   // quiet recordings are enlarged

  // 1) event windows (behind the waveform), each with a 2px gap on both sides
  onsets.forEach((onset, k) => {
    const start = Math.max(0, onset - signal.PRE_ROLL_SAMPLES);
    const x0 = toX(start) + 1;
    const x1 = Math.max(x0 + 2, toX(Math.min(n, start + signal.CLIP_SAMPLES)) - 1);
    const isCough = accepted.has(k);
    g.globalAlpha = 0.14;
    g.fillStyle = isCough ? cough : other;
    g.fillRect(x0, top, x1 - x0, height - top);
    g.globalAlpha = 1;
    g.fillStyle = isCough ? cough : other;
    g.fillRect(x0, top, x1 - x0, 3);    // solid cap = the mark that carries colour
    g.fillStyle = textInk;
    g.font = "600 11px system-ui, -apple-system, 'Segoe UI', sans-serif";
    g.textBaseline = "top";
    g.fillText(String(k + 1), x0 + 2, 2);
  });

  // 2) baseline
  g.fillStyle = baseline;
  g.fillRect(0, Math.round(mid), width, 1);

  // 3) waveform: min/max of the samples under each pixel column
  g.fillStyle = ink;
  const perPixel = n / width;
  for (let px = 0; px < width; px++) {
    const a = Math.floor(px * perPixel);
    const b = Math.min(n, Math.floor((px + 1) * perPixel) + 1);
    let lo = 0;
    let hi = 0;
    for (let i = a; i < b; i++) {
      if (x[i] < lo) lo = x[i];
      if (x[i] > hi) hi = x[i];
    }
    const y0 = mid - hi * amp;
    const y1 = mid - lo * amp;
    g.fillRect(px, y0, 1, Math.max(1, y1 - y0));
  }
}
