// Unit tests of the app's signal processing:  node --test tests/js/
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resample, frameEnergyDb, findEvents, extractClips, liveEvents, clippedFraction } from "../../app/js/dsp.js";
import { parseWav, encodeWav } from "../../app/js/wav.js";

const cfg = JSON.parse(readFileSync(new URL("../../app/models/pipeline_config.json", import.meta.url))).signal;

function sine(freq, sr, seconds = 1, amp = 0.5) {
  return Float32Array.from({ length: Math.round(sr * seconds) }, (_, i) => amp * Math.sin((2 * Math.PI * freq * i) / sr));
}

/** Quiet noise with decaying noise bursts ("coughs") at the given seconds. */
function recordingWith(starts, sr = 16000, seconds = 5) {
  let seed = 42;
  const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648) * 2 - 1;
  const x = Float32Array.from({ length: sr * seconds }, () => rand() * 0.001);
  for (const s of starts) {
    const n = Math.round(0.25 * sr);
    const i0 = Math.round(s * sr);
    for (let i = 0; i < n; i++) x[i0 + i] += 0.3 * rand() * Math.exp(-i / (0.3 * n));
  }
  return x;
}

test("resampling 48 kHz -> 16 kHz keeps a 1 kHz tone", () => {
  const y = resample(sine(1000, 48000), 48000, 16000, cfg.RESAMPLE_HALF_WIDTH, cfg.RESAMPLE_ROLLOFF);
  const expected = sine(1000, 16000);
  assert.equal(y.length, 16000);
  let worst = 0;
  for (let i = 100; i < y.length - 100; i++) worst = Math.max(worst, Math.abs(y[i] - expected[i]));
  assert.ok(worst < 0.01, `max error ${worst}`);
});

test("resampling removes frequencies the new rate cannot hold", () => {
  const y = resample(sine(12000, 48000), 48000, 16000, cfg.RESAMPLE_HALF_WIDTH, cfg.RESAMPLE_ROLLOFF);
  let sum = 0;
  for (let i = 100; i < y.length - 100; i++) sum += y[i] * y[i];
  assert.ok(Math.sqrt(sum / (y.length - 200)) < 0.01);
});

test("a full-scale sine is about -3 dBFS", () => {
  const e = frameEnergyDb(sine(1000, 16000, 1, 1.0), cfg.FRAME_SAMPLES, cfg.HOP_SAMPLES);
  assert.ok(e.every((v) => Math.abs(v + 3.01) < 0.05));
});

test("finds each cough and nothing in silence", () => {
  const starts = [0.5, 1.3, 2.1, 2.9];
  const { events } = findEvents(recordingWith(starts), cfg);
  assert.equal(events.length, 4);
  events.forEach((e, k) => assert.ok(Math.abs(e.onsetSample / 16000 - starts[k]) < 0.03));
  assert.equal(findEvents(new Float32Array(32000), cfg).events.length, 0);
});

test("clips are 0.5 s and start 50 ms before the onset", () => {
  const x = recordingWith([1.0, 2.0]);
  const { events, clips } = extractClips(x, cfg, 10);
  assert.equal(clips.length, events.length * cfg.CLIP_SAMPLES);
  const start = events[0].onsetSample - cfg.PRE_ROLL_SAMPLES;
  assert.equal(clips[0], x[start]);
});

test("the live counter at 48 kHz sees the same coughs", () => {
  const x16 = recordingWith([0.6, 1.4, 2.2]);
  const x48 = resample(x16, 16000, 48000, cfg.RESAMPLE_HALF_WIDTH, cfg.RESAMPLE_ROLLOFF);
  assert.equal(liveEvents(x48, 48000, cfg).length, findEvents(x16, cfg).events.length);
});

test("clipping is measured", () => {
  assert.equal(clippedFraction(Float32Array.from([0, 1, -1, 0.5]), cfg.CLIP_LEVEL), 0.5);
});

test("WAV: write float32, read back exactly", () => {
  const x = sine(440, 22050, 0.1);
  const { samples, sampleRate } = parseWav(encodeWav(x, 22050));
  assert.equal(sampleRate, 22050);
  assert.deepEqual(Array.from(samples), Array.from(x));
});

test("WAV: 16-bit stereo is averaged to mono", () => {
  const frames = [[16384, -16384], [32767, 32767]];
  const buf = new ArrayBuffer(44 + frames.length * 4);
  const v = new DataView(buf);
  const tag = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  tag(0, "RIFF"); v.setUint32(4, 36 + frames.length * 4, true); tag(8, "WAVE");
  tag(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 2, true);
  v.setUint32(24, 8000, true); v.setUint32(28, 32000, true); v.setUint16(32, 4, true); v.setUint16(34, 16, true);
  tag(36, "data"); v.setUint32(40, frames.length * 4, true);
  frames.forEach(([l, r], i) => { v.setInt16(44 + i * 4, l, true); v.setInt16(46 + i * 4, r, true); });
  const { samples } = parseWav(buf);
  assert.equal(samples[0], 0);
  assert.equal(samples[1], Math.fround(32767 / 32768));
});

test("WAV: other files are refused", () => {
  assert.throws(() => parseWav(new ArrayBuffer(10)));
});
