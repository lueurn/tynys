// The screening logic with FAKE models (no ONNX needed):  node --test tests/js/
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { screen, regression, answeredFraction, chooseModel, isAnswered } from "../../app/js/screening.js";

const cfg = JSON.parse(readFileSync(new URL("../../app/models/pipeline_config.json", import.meta.url)));
const spec = (features, coef, extra = {}) => ({
  features,
  median: Object.fromEntries(features.map((f) => [f, 0])),
  mean: Object.fromEntries(features.map((f) => [f, 0])),
  std: Object.fromEntries(features.map((f) => [f, 1])),
  coef: Object.fromEntries(features.map((f, i) => [f, coef[i]])),
  intercept: -1,
  threshold_logit: 0,
  high_risk_logit: 1,
  ...extra,
});
const fusion = spec(["age", "fever", "night_sweats", "weight_loss", "audio_score"], [0.01, 1, 1, 1, 1]);
const audioOnly = spec(["audio_score"], [1]);

function coughs(n, sr = 16000) {
  const x = new Float32Array(sr * 6);
  for (let k = 0; k < n; k++) {
    const i0 = Math.round((0.8 + k * 0.9) * sr);
    for (let i = 0; i < 4000; i++) x[i0 + i] = 0.3 * Math.sin(i * 0.7) * Math.exp(-i / 1200);
  }
  return x;
}

/** Fake models: the detector accepts everything (or nothing); the TB model returns `tb`. */
function models({ accept = true, tb = 0.5 } = {}) {
  return {
    cfg, fusion, audioOnly,
    runModel: async (name, clips, n) => Float32Array.from({ length: n }, () => (name === "detector" ? (accept ? 5 : -5) : tb)),
  };
}

test("quality gates: too loud, no sound, not enough coughs", async () => {
  assert.equal((await screen(Float32Array.from({ length: 16000 }, (_, i) => (i % 2 ? 1 : -1)), null, models())).status, "too_loud");
  assert.equal((await screen(new Float32Array(32000), null, models())).status, "no_sound");
  const r = await screen(coughs(5), null, models({ accept: false }));
  assert.equal(r.status, "not_enough_coughs");
  assert.equal(r.nCoughs, 0);
});

test("cough only: risk = intercept + coef * standardised audio score", async () => {
  const r = await screen(coughs(5), null, models({ tb: 1.5 }));
  assert.equal(r.status, "ok");
  assert.equal(r.model, "audio_only");
  assert.equal(r.nCoughs, 5);
  assert.ok(Math.abs(r.riskLogit - (-1 + 1.5)) < 1e-12);
  assert.equal(r.level, "medium");          // 0 <= 0.5 < 1
  assert.equal(r.refer, true);
});

test("answers switch to the fusion model only when enough are given", async () => {
  const answers = { age: 30, fever: 1, night_sweats: 1, weight_loss: null };   // 3 of 4 = 0.75
  const r = await screen(coughs(5), answers, models({ tb: 0 }));
  assert.equal(r.model, "fusion");
  assert.ok(Math.abs(r.riskLogit - (-1 + 0.3 + 1 + 1 + 0)) < 1e-12);   // unanswered -> median 0
  assert.equal(r.level, "high");
  assert.equal(r.topReasons.length, 3);
  const few = await screen(coughs(5), { age: 30, fever: 1 }, models({ tb: 0 }));  // 2 of 4
  assert.equal(few.model, "audio_only");
});

test("an answer with weight 0 is never shown as a reason", async () => {
  const zero = spec(["fever", "haemoptysis", "audio_score"], [1, 0, 1]);
  const r = await screen(coughs(5), { fever: 1, haemoptysis: 1 }, { ...models({ tb: 0.5 }), fusion: zero });
  assert.equal(r.model, "fusion");
  assert.deepEqual(r.topReasons.map(([f]) => f), ["fever", "audio_score"]);
});

test("answered fraction and what counts as an answer", () => {
  assert.equal(answeredFraction(fusion, null), 0);
  assert.equal(answeredFraction(fusion, { age: 1, fever: 0 }), 0.5);
  assert.equal(chooseModel({ cfg, fusion }, { age: 1, fever: 0, night_sweats: 0 }), "fusion");
  assert.ok(isAnswered(0) && isAnswered(false) && !isAnswered(null) && !isAnswered(NaN) && !isAnswered("yes"));
});

test("contributions add up to the risk score", () => {
  const { z, contributions } = regression(fusion, { age: 50, fever: 1, night_sweats: 0, weight_loss: 1, audio_score: -2 });
  const sum = contributions.reduce((a, [, p]) => a + p, fusion.intercept);
  assert.ok(Math.abs(sum - z) < 1e-12);
  assert.equal(contributions[0][0], "audio_score");     // sorted by size: |-2| is the largest
});
