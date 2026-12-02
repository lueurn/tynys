// The complete screening of one patient (twin of tynys/pipeline.py).
//
// It does not know about the microphone or the screen: it receives samples
// at 16 kHz, the answers to the questions, and a function `runModel(name,
// clips, n)` that returns one logit per clip. That makes it testable in
// Node.js with fake models (tests/js/screening.test.mjs), and
// tests/test_js_parity.py checks that it gives the same numbers as Python.

import { clippedFraction, extractClips } from "./dsp.js";

export const sigmoid = (z) => 1 / (1 + Math.exp(-z));

/** A number (or true/false) is an answer; null, undefined, NaN and text are not. */
export function isAnswered(v) {
  if (typeof v === "boolean") return true;
  return typeof v === "number" && !Number.isNaN(v);
}

/** Logistic regression from the exported JSON: logit + per-feature contributions. */
export function regression(spec, values) {
  let z = spec.intercept;
  const contributions = [];
  for (const f of spec.features) {
    const raw = values[f];
    const v = isAnswered(raw) ? Number(raw) : spec.median[f];   // unanswered -> typical value
    const part = (spec.coef[f] * (v - spec.mean[f])) / spec.std[f];
    z += part;
    contributions.push([f, part]);
  }
  contributions.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  return { z, contributions };
}

/** Share of the model's questions that have an answer (0..1). */
export function answeredFraction(spec, answers) {
  const questions = spec.features.filter((f) => f !== "audio_score");
  if (!answers || questions.length === 0) return 0;
  return questions.filter((f) => isAnswered(answers[f])).length / questions.length;
}

/** Which regression to use: "fusion" (cough + questions) or "audio_only". */
export function chooseModel(models, answers) {
  const enough = answeredFraction(models.fusion, answers) >= models.cfg.signal.MIN_ANSWERED_FRACTION;
  return enough ? "fusion" : "audio_only";
}

/**
 * Screen one recording.
 * @param {Float32Array} samples16k  mono audio at 16 kHz, values in [-1, 1]
 * @param {object|null} answers      {feature: number | null}, or null = no questions
 * @param {object} models            {cfg, fusion, audioOnly, runModel}
 * @param {function} onStep          optional progress callback ("find" | "detect" | "tb" | "risk")
 */
export async function screen(samples16k, answers, models, onStep = async () => {}) {
  const { cfg, fusion, audioOnly, runModel } = models;
  const s = cfg.signal;
  if (clippedFraction(samples16k, s.CLIP_LEVEL) > s.MAX_CLIPPED_FRACTION) {
    return { status: "too_loud" };
  }
  await onStep("find");
  const { events, clips, noiseDb } = extractClips(samples16k, s, s.MAX_COUGHS_PER_SESSION);
  const n = events.length;
  if (n === 0) return { status: "no_sound", noiseDb };

  // 1) cough detector: which sounds are real coughs?
  await onStep("detect");
  const det = await runModel("detector", clips, n);
  const accepted = [];
  det.forEach((logit, k) => { if (logit > cfg.detector.threshold_logit) accepted.push(k); });
  const result = {
    nEvents: n,
    nCoughs: accepted.length,
    onsets: events.map((e) => e.onsetSample),
    events,
    detectorLogits: Array.from(det),
    accepted,
    noiseDb,
  };
  if (accepted.length < s.MIN_VALID_COUGHS) return { ...result, status: "not_enough_coughs" };

  // 2) TB cough model on the accepted coughs, averaged
  await onStep("tb");
  const L = s.CLIP_SAMPLES;
  const good = new Float32Array(accepted.length * L);
  accepted.forEach((k, j) => good.set(clips.subarray(k * L, (k + 1) * L), j * L));
  const tb = Array.from(await runModel("tb", good, accepted.length));
  const audioScore = tb.reduce((a, b) => a + b, 0) / tb.length;

  // 3) questions + cough score -> risk
  await onStep("risk");
  const model = chooseModel(models, answers);
  const spec = model === "fusion" ? fusion : audioOnly;
  const { z, contributions } = regression(spec, { ...(answers || {}), audio_score: audioScore });
  const level = z >= spec.high_risk_logit ? "high" : z >= spec.threshold_logit ? "medium" : "low";
  return {
    ...result,
    status: "ok",
    model,
    tbLogits: tb,
    audioScore,
    riskLogit: z,
    riskProbability: sigmoid(z),
    refer: z >= spec.threshold_logit,
    level,
    thresholdLogit: spec.threshold_logit,
    highRiskLogit: spec.high_risk_logit,
    contributions,
    // "why?": the 3 answers that moved the risk most. An answer with weight 0
    // did not move it, so it is never shown as a reason.
    topReasons: contributions.filter(([, part]) => part !== 0).slice(0, 3),
  };
}
