// Signal processing for the phone app.
//
// This file is the JavaScript twin of tynys/audio.py and tynys/segment.py.
// The formulas are the same line by line; tests/test_js_parity.py runs this
// file in Node.js and checks that it returns the same numbers as Python.
// All constants come from models/pipeline_config.json (written by Python).

/** Windowed-sinc resampling (see audio.resample in Python). */
export function resample(x, srIn, srOut, halfWidth, rolloff) {
  if (srIn === srOut) return Float32Array.from(x);
  const ratio = srOut / srIn;
  const cutoff = Math.min(1.0, ratio) * rolloff;
  const nOut = Math.floor(x.length * ratio);
  const out = new Float32Array(nOut);
  const W = halfWidth;
  for (let i = 0; i < nOut; i++) {
    const t = i / ratio;                 // fractional position in the input
    const base = Math.floor(t);
    let acc = 0.0;
    for (let k = base - W + 1; k <= base + W; k++) {
      if (k < 0 || k >= x.length) continue;
      const d = t - k;
      if (Math.abs(d) >= W) continue;
      const window = 0.5 * (1.0 + Math.cos(Math.PI * d / W));
      const arg = cutoff * d;
      const sinc = arg === 0 ? 1.0 : Math.sin(Math.PI * arg) / (Math.PI * arg);
      acc += x[k] * cutoff * sinc * window;
    }
    out[i] = acc;
  }
  return out;
}

/** Loudness of every 25 ms frame in dBFS (see audio.frame_energy_db). */
export function frameEnergyDb(x, frame, hop) {
  if (x.length < frame) return new Float64Array(0);
  const nFrames = 1 + Math.floor((x.length - frame) / hop);
  const csum = new Float64Array(x.length + 1);       // running sum of squares
  for (let i = 0; i < x.length; i++) csum[i + 1] = csum[i] + x[i] * x[i];
  const out = new Float64Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    const s = f * hop;
    const energy = (csum[s + frame] - csum[s]) / frame;
    out[f] = 10.0 * Math.log10(energy + 1e-12);
  }
  return out;
}

/** Sort and take element floor(p/100 * (n-1)) (see segment.percentile_floor). */
export function percentileFloor(values, p) {
  const s = Float64Array.from(values).sort();
  return s[Math.floor((p / 100.0) * (s.length - 1))];
}

/** Share of samples at full scale (distortion). */
export function clippedFraction(x, level) {
  if (x.length === 0) return 0;
  let n = 0;
  for (let i = 0; i < x.length; i++) if (Math.abs(x[i]) >= level) n++;
  return n / x.length;
}

/** Cough-like sound events (see segment.find_events). */
export function findEvents(x, cfg) {
  const e = frameEnergyDb(x, cfg.FRAME_SAMPLES, cfg.HOP_SAMPLES);
  const n = e.length;
  if (n === 0) return { events: [], noiseDb: -120.0 };
  const noiseDb = percentileFloor(e, cfg.NOISE_PERCENTILE);
  const threshold = Math.max(noiseDb + cfg.ONSET_DB_ABOVE_NOISE, cfg.ABSOLUTE_MIN_DB);

  // 1) runs of consecutive active frames [start, end)
  const runs = [];
  let i = 0;
  while (i < n) {
    if (e[i] > threshold) {
      let j = i;
      while (j < n && e[j] > threshold) j++;
      runs.push([i, j]);
      i = j;
    } else {
      i++;
    }
  }
  // 2) merge runs separated by a short gap
  const merged = [];
  for (const [start, end] of runs) {
    const last = merged[merged.length - 1];
    if (last && start - last[1] < cfg.MERGE_GAP_FRAMES) last[1] = end;
    else merged.push([start, end]);
  }
  // 3) drop clicks and onsets too close to the previous one
  const events = [];
  let lastOnset = null;
  for (const [start, end] of merged) {
    if (end - start < cfg.MIN_EVENT_FRAMES) continue;
    if (lastOnset !== null && start - lastOnset < cfg.MIN_ONSET_DISTANCE_FRAMES) continue;
    let peak = -Infinity;
    for (let f = start; f < end; f++) peak = Math.max(peak, e[f]);
    events.push({
      onsetSample: start * cfg.HOP_SAMPLES,
      lengthFrames: end - start,
      peakDb: peak,
      snrDb: peak - noiseDb,
    });
    lastOnset = start;
  }
  return { events, noiseDb };
}

/** 0.5 s window starting PRE_ROLL before the onset, zero-padded. */
export function cutClip(x, onsetSample, cfg) {
  const start = Math.max(0, onsetSample - cfg.PRE_ROLL_SAMPLES);
  const clip = new Float32Array(cfg.CLIP_SAMPLES);
  const piece = x.subarray(start, Math.min(x.length, start + cfg.CLIP_SAMPLES));
  clip.set(piece);
  return clip;
}

/**
 * Live cough counter while recording. Runs the same event rules directly on
 * the microphone's own sample rate (frames scaled to the same 25 ms / 10 ms),
 * so it is cheap enough to call 4 times per second. Only used for the
 * on-screen counter; the real analysis always runs on the 16 kHz signal.
 */
export function liveEvents(x, sampleRate, cfg) {
  const scale = sampleRate / cfg.SAMPLE_RATE;
  const scaled = {
    ...cfg,
    FRAME_SAMPLES: Math.round(cfg.FRAME_SAMPLES * scale),
    HOP_SAMPLES: Math.round(cfg.HOP_SAMPLES * scale),
  };
  return findEvents(x, scaled).events;
}

/** Events + their clips packed into one Float32Array (n * CLIP_SAMPLES). */
export function extractClips(x, cfg, maxClips) {
  let { events, noiseDb } = findEvents(x, cfg);
  if (maxClips !== undefined) events = events.slice(0, maxClips);
  const data = new Float32Array(events.length * cfg.CLIP_SAMPLES);
  events.forEach((ev, k) => data.set(cutClip(x, ev.onsetSample, cfg), k * cfg.CLIP_SAMPLES));
  return { events, clips: data, noiseDb };
}
