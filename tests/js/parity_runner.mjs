// Helper for tests/test_js_parity.py: runs the JavaScript signal processing
// and regression on inputs written by Python, and writes the outputs back.
//
//   node tests/js/parity_runner.mjs <folder>
//
// <folder>/job.json = {cfg, cases: [{name, sampleRate}], regressions: [{spec, answers}]}
// <folder>/<name>.in.f32 = the input samples (float32, little endian)

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { resample, frameEnergyDb, extractClips } from "../../app/js/dsp.js";
import { regression, answeredFraction } from "../../app/js/screening.js";
import { parseWav } from "../../app/js/wav.js";

const dir = process.argv[2];
const job = JSON.parse(readFileSync(join(dir, "job.json"), "utf8"));
const cfg = job.cfg;
const out = { cases: {}, regressions: [], wavs: {} };

const readF32 = (file) => {
  const buf = readFileSync(file);
  return new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
};
const write = (file, typed) => writeFileSync(join(dir, file), Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength));

for (const c of job.cases) {
  const x = readF32(join(dir, `${c.name}.in.f32`));
  const x16 = c.sampleRate === cfg.SAMPLE_RATE ? x : resample(x, c.sampleRate, cfg.SAMPLE_RATE, cfg.RESAMPLE_HALF_WIDTH, cfg.RESAMPLE_ROLLOFF);
  write(`${c.name}.x16.f32`, x16);
  write(`${c.name}.energy.f64`, frameEnergyDb(x16, cfg.FRAME_SAMPLES, cfg.HOP_SAMPLES));
  const { events, clips, noiseDb } = extractClips(x16, cfg, cfg.MAX_COUGHS_PER_SESSION);
  write(`${c.name}.clips.f32`, clips);
  out.cases[c.name] = { noiseDb, events };
}

for (const r of job.regressions) {
  const { z, contributions } = regression(r.spec, r.answers);
  out.regressions.push({ z, contributions, answeredFraction: answeredFraction(r.spec, r.answers) });
}

for (const name of job.wavs || []) {
  const buf = readFileSync(join(dir, name));
  const { samples, sampleRate } = parseWav(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  write(`${name}.parsed.f32`, samples);
  out.wavs[name] = { sampleRate, length: samples.length };
}

writeFileSync(join(dir, "results.json"), JSON.stringify(out));
