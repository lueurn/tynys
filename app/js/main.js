// The app's screens and what happens when buttons are pressed.
//
// Flow:  home -> consent -> questions -> record -> analysing -> result
//                                                            \-> error
// The actual screening is in screening.js (no user interface there), so
// this file only collects input, shows progress and draws results.

import { t, setLang, getLang, applyI18n, LANGS, fmt } from "./i18n.js";
import { loadModels } from "./models.js";
import { Recorder, levelDb } from "./recorder.js";
import { resample, liveEvents } from "./dsp.js";
import { screen, answeredFraction, chooseModel } from "./screening.js";
import { parseWav, encodeWav } from "./wav.js";
import { drawWaveform } from "./waveform.js";
import { questionList, renderQuestions, readAnswers, describeAnswer } from "./questions.js";
import { loadLog, addToLog, clearLog, logEntry, logToCsv } from "./history.js";

const $ = (selector) => document.querySelector(selector);

const state = {
  models: null,
  features: [],       // questions asked = features of the fusion model
  answers: null,      // {feature: number|null}, or null when questions were skipped
  recorder: null,
  timer: null,
  last: null,         // {samples16k, result, answers} of the last analysis
  screen: "home",
};

// ---------------------------------------------------------------------------
// Screens and navigation
// ---------------------------------------------------------------------------
const SCREENS = ["home", "consent", "questions", "record", "analysing", "result", "error", "log", "about"];

function show(name, { push = true } = {}) {
  for (const s of SCREENS) document.getElementById(`screen-${s}`).hidden = s !== name;
  state.screen = name;
  window.scrollTo(0, 0);
  document.querySelector(`#screen-${name} [tabindex="-1"]`)?.focus({ preventScroll: true });
  if (!push) return;
  // Android "back" should move between screens, not close the app.
  const transient = name === "analysing" || history.state?.screen === "analysing";
  if (transient) history.replaceState({ screen: name }, "");
  else if (history.state?.screen !== name) history.pushState({ screen: name }, "");
}

window.addEventListener("popstate", (event) => {
  if (state.recorder) stopRecording(false);
  let target = event.state?.screen || "home";
  if (target === "analysing" || target === "record") target = "questions";
  if ((target === "result" || target === "error") && !state.last) target = "home";
  show(target, { push: false });
});

document.addEventListener("click", (event) => {
  const go = event.target.closest("[data-go]");
  if (go) show(go.dataset.go);
});

const pause = (ms = 20) => new Promise((resolve) => setTimeout(resolve, ms));

function download(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function stamp() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

// ---------------------------------------------------------------------------
// Language
// ---------------------------------------------------------------------------
function setupLanguage() {
  const select = $("#lang");
  for (const [code, name] of Object.entries(LANGS)) select.append(new Option(name, code));
  select.value = getLang();
  select.addEventListener("change", () => {
    setLang(select.value);
    refreshTexts();
  });
}

/** Re-draw every text after a language change. */
function refreshTexts() {
  applyI18n();
  updateModelStatus();
  if (state.features.length) updateQuestionStatus();
  if (state.last && state.screen === "result") renderResult();
  if (state.last && state.screen === "error") renderError();
  if (state.screen === "log") renderLog();
  if (state.screen === "about") renderAbout();
  updateRecordTexts();
}

// ---------------------------------------------------------------------------
// Start-up: models, service worker, sample recording
// ---------------------------------------------------------------------------
let modelError = null;

function updateModelStatus() {
  const status = $("#model-status");
  if (modelError) status.textContent = t("models_failed", { error: modelError });
  else status.textContent = state.models ? t("models_ready") : t("loading_models");
}

async function start() {
  setupLanguage();
  applyI18n();
  history.replaceState({ screen: "home" }, "");
  updateModelStatus();

  if ("serviceWorker" in navigator && location.protocol !== "file:") {
    navigator.serviceWorker.register("sw.js").then(() => navigator.serviceWorker.ready)
      .then(() => { $("#offline-status").hidden = false; })
      .catch((err) => console.warn("service worker:", err));
  }

  try {
    state.models = await loadModels("models/");
  } catch (err) {
    console.error(err);
    modelError = err.message || String(err);
    updateModelStatus();
    return;
  }
  const { models } = state;
  $("#demo-banner").hidden = !models.isDemo;
  state.features = questionList(models.fusion);
  renderQuestions($("#questions"), state.features);
  applyI18n($("#questions"));
  updateQuestionStatus();
  for (const id of ["#btn-new", "#btn-file", "#btn-sample"]) $(id).disabled = false;
  updateModelStatus();

  // Optional sample recording (app/samples/sample.wav) for demonstrations.
  fetch("samples/sample.wav", { method: "HEAD" })
    .then((r) => { $("#btn-sample").hidden = !r.ok; })
    .catch(() => {});
  window.__tynysReady = true;          // used by the automated browser tests
}

// ---------------------------------------------------------------------------
// Home, consent and questions
// ---------------------------------------------------------------------------
function newPatient() {
  state.answers = null;
  state.last = null;
  $("#consent-check").checked = false;
  $("#btn-consent-next").disabled = true;
  renderQuestions($("#questions"), state.features);
  updateQuestionStatus();
  show("consent");
}

function updateQuestionStatus() {
  if (!state.models) return;
  const answers = readAnswers($("#questions"), state.features);
  const total = state.features.length;
  const n = state.features.filter((f) => answers[f] !== null && answers[f] !== undefined).length;
  $("#q-progress").textContent = t("q_progress", { n, total });
  const model = chooseModel(state.models, answers);
  $("#q-model").textContent = t(model === "fusion" ? "q_model_fusion" : "q_model_audio");
  $("#q-model").dataset.model = model;
}

$("#btn-new").addEventListener("click", newPatient);
$("#btn-next-patient").addEventListener("click", newPatient);
$("#consent-check").addEventListener("change", (e) => { $("#btn-consent-next").disabled = !e.target.checked; });
$("#btn-consent-next").addEventListener("click", () => show("questions"));
$("#questions").addEventListener("input", updateQuestionStatus);
$("#questions").addEventListener("change", updateQuestionStatus);
$("#questions").addEventListener("submit", (e) => e.preventDefault());
$("#btn-skip").addEventListener("click", () => { state.answers = null; show("record"); resetRecordScreen(); });
$("#btn-q-next").addEventListener("click", () => {
  state.answers = readAnswers($("#questions"), state.features);
  show("record");
  resetRecordScreen();
});

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------
let liveCount = 0;
let recPhase = "ready";

function updateRecordTexts() {
  const s = state.models?.cfg.signal;
  if (!s) return;
  $("#rec-phase").textContent = t(recPhase === "quiet" ? "rec_quiet" : recPhase === "cough" ? "rec_cough" : "rec_ready");
  $("#rec-counter").textContent = recPhase === "ready" ? "" : t("rec_counter", { n: Math.min(liveCount, s.TARGET_COUGHS), target: s.TARGET_COUGHS });
  $("#btn-rec").setAttribute("aria-label", t(recPhase === "ready" ? "btn_start_rec" : "btn_stop"));
}

function resetRecordScreen() {
  const s = state.models.cfg.signal;
  liveCount = 0;
  recPhase = "ready";
  const dots = $("#rec-dots");
  dots.replaceChildren(...Array.from({ length: s.TARGET_COUGHS }, () => document.createElement("span")));
  $("#rec-time").textContent = "";
  $("#meter-fill").style.width = "0%";
  $("#btn-rec").classList.remove("recording");
  $("#btn-rec-stop").hidden = true;
  $("#rec-error").hidden = true;
  updateRecordTexts();
}

function showRecordError(text) {
  $("#rec-error").textContent = text;
  $("#rec-error").hidden = false;
}

async function startRecording() {
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
    showRecordError(t("mic_unavailable"));
    return;
  }
  const recorder = new Recorder();
  try {
    await recorder.start((chunk) => {
      const db = levelDb(chunk);
      const fill = $("#meter-fill");
      fill.style.width = `${Math.max(0, Math.min(100, ((db + 60) / 60) * 100))}%`;
      fill.classList.toggle("hot", db > -3);
    });
  } catch (err) {
    console.warn(err);
    await recorder.stop();
    showRecordError(t("mic_denied"));
    return;
  }
  state.recorder = recorder;
  $("#rec-error").hidden = true;
  $("#btn-rec").classList.add("recording");
  $("#btn-rec-stop").hidden = false;
  recPhase = "quiet";
  updateRecordTexts();
  state.timer = setInterval(recordingTick, 250);
}

/** 4 times per second: update the counter and stop automatically. */
function recordingTick() {
  const recorder = state.recorder;
  if (!recorder || !recorder.sampleRate) return;
  const s = state.models.cfg.signal;
  const seconds = recorder.length / recorder.sampleRate;
  const events = liveEvents(recorder.samples(), recorder.sampleRate, s);
  liveCount = events.length;
  const newPhase = seconds < s.QUIET_SECONDS ? "quiet" : "cough";
  if (newPhase !== recPhase) recPhase = newPhase;
  [...$("#rec-dots").children].forEach((dot, i) => dot.classList.toggle("on", i < liveCount));
  $("#rec-time").textContent = t("rec_time", { s: fmt(seconds, 0), max: s.MAX_RECORDING_SECONDS });
  updateRecordTexts();

  const lastOnset = events.length ? events[events.length - 1].onsetSample / recorder.sampleRate : 0;
  const enough = liveCount >= s.TARGET_COUGHS && seconds - lastOnset >= s.STOP_AFTER_LAST_SECONDS;
  if (enough || seconds >= s.MAX_RECORDING_SECONDS) stopRecording(true);
}

async function stopRecording(analyseIt) {
  clearInterval(state.timer);
  state.timer = null;
  const recorder = state.recorder;
  state.recorder = null;
  if (!recorder) return;
  const { samples, sampleRate } = await recorder.stop();
  resetRecordScreen();
  if (analyseIt) await analyse(samples, sampleRate);
}

$("#btn-rec").addEventListener("click", () => (state.recorder ? stopRecording(true) : startRecording()));
$("#btn-rec-stop").addEventListener("click", () => stopRecording(true));
$("#btn-rec-cancel").addEventListener("click", async () => {
  await stopRecording(false);
  show("questions");
});

// ---------------------------------------------------------------------------
// Audio files (and the sample recording)
// ---------------------------------------------------------------------------
let fileUsesAnswers = false;

async function decodeFile(buffer) {
  try {
    return parseWav(buffer);           // exact samples, like Python's soundfile
  } catch {
    // Not a WAV: let the browser decode it, directly at 16 kHz.
    const ctx = new OfflineAudioContext(1, 1, 16000);
    const audio = await ctx.decodeAudioData(buffer.slice(0));
    const n = audio.numberOfChannels;
    const out = new Float32Array(audio.length);
    for (let c = 0; c < n; c++) {
      const ch = audio.getChannelData(c);
      for (let i = 0; i < out.length; i++) out[i] += ch[i] / n;
    }
    return { samples: out, sampleRate: audio.sampleRate };
  }
}

async function analyseBuffer(buffer) {
  let decoded;
  try {
    decoded = await decodeFile(buffer);
  } catch (err) {
    showError(t("err_file", { error: err.message || String(err) }));
    return;
  }
  await analyse(decoded.samples, decoded.sampleRate);
}

function pickFile(useAnswers) {
  fileUsesAnswers = useAnswers;
  $("#file-input").value = "";
  $("#file-input").click();
}

$("#btn-file").addEventListener("click", () => pickFile(false));
$("#btn-rec-file").addEventListener("click", () => pickFile(true));
$("#file-input").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  if (!fileUsesAnswers) state.answers = null;
  await analyseBuffer(await file.arrayBuffer());
});
$("#btn-sample").addEventListener("click", async () => {
  state.answers = null;
  const response = await fetch("samples/sample.wav");
  await analyseBuffer(await response.arrayBuffer());
});

// ---------------------------------------------------------------------------
// Analysis
// ---------------------------------------------------------------------------
async function analyse(samples, sampleRate) {
  const { cfg } = state.models;
  const s = cfg.signal;
  show("analysing");
  document.querySelectorAll("#an-steps li").forEach((li) => { li.className = ""; });
  await pause(30);                     // let the screen appear first
  try {
    const x16 = sampleRate === s.SAMPLE_RATE
      ? Float32Array.from(samples)
      : resample(samples, sampleRate, s.SAMPLE_RATE, s.RESAMPLE_HALF_WIDTH, s.RESAMPLE_ROLLOFF);
    const result = await screen(x16, state.answers, state.models, async (step) => {
      let reached = false;
      document.querySelectorAll("#an-steps li").forEach((li) => {
        if (li.dataset.step === step) { li.className = "active"; reached = true; } else if (!reached) li.className = "done";
      });
      await pause(30);
    });
    state.last = { samples16k: x16, result, answers: state.answers };
    window.__tynysLastResult = result;   // read by the automated browser tests
    addToLog(logEntry(result, cfg.model_version));
    if (result.status === "ok") {
      renderResult();
      show("result");
    } else {
      renderError();
      show("error");
    }
  } catch (err) {
    console.error(err);
    showError(t("err_generic", { error: err.message || String(err) }));
  }
}

function showError(text) {
  state.last = null;
  $("#error-text").textContent = text;
  $("#error-details").replaceChildren();
  show("error");
}

$("#btn-again").addEventListener("click", () => { show("record"); resetRecordScreen(); });
$("#btn-error-again").addEventListener("click", () => { show("record"); resetRecordScreen(); });

// ---------------------------------------------------------------------------
// Result screen
// ---------------------------------------------------------------------------
const ICONS = {
  low: '<svg class="icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="m8 12.5 2.7 2.7L16.5 9.5"/></svg>',
  medium: '<svg class="icon" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v6m0 3.5v.5"/></svg>',
  high: '<svg class="icon" viewBox="0 0 24 24"><path d="M12 3 2 20h20L12 3Zm0 6v5m0 3v.5"/></svg>',
};

function featureName(f) {
  if (f === "cough_weeks") return t("f_cough_weeks_short");
  return t(`f_${f}`);
}

function renderResult() {
  const { result, answers } = state.last;
  const card = $("#result-card");
  card.className = `result-card level-${result.level}`;
  $("#result-icon").innerHTML = ICONS[result.level];
  $("#result-title").textContent = t(`level_${result.level}`);
  $("#result-advice").textContent = t(`advice_${result.level}`);
  renderGauge($("#gauge"), result.riskLogit, result.thresholdLogit, result.highRiskLogit);

  const list = $("#reasons");
  list.replaceChildren();
  for (const [feature, part] of result.topReasons) {
    const li = document.createElement("li");
    li.className = part >= 0 ? "up" : "down";
    const arrow = document.createElement("span");
    arrow.className = "arrow";
    arrow.setAttribute("aria-hidden", "true");
    arrow.textContent = part >= 0 ? "▲" : "▼";
    const text = document.createElement("span");
    const value = feature === "audio_score" ? "" : `: ${describeAnswer(feature, answers?.[feature])}`;
    text.textContent = `${featureName(feature)}${value} — ${t(part >= 0 ? "reason_up" : "reason_down")}`;
    li.append(arrow, text);
    list.append(li);
  }
  $("#result-meta").textContent = `${t(result.model === "fusion" ? "model_fusion" : "model_audio_only")} · ${t("coughs_used", { n: result.nCoughs })}`;
  renderDetails($("#details-body"), state.last);
}

/** Position of the risk score between "low", "raised" and "high".
 *  Zone widths are proportional to the logit scale, so the marker is honest;
 *  the names go in a legend below (a narrow zone never has to fit a word). */
function renderGauge(container, z, threshold, high) {
  const lo = threshold - 3;
  const hi = Math.max(high, threshold) + 3;
  const pos = (v) => ((Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo)) * 100;
  container.replaceChildren();
  const track = document.createElement("div");
  track.className = "gauge-track";
  const legend = document.createElement("p");
  legend.className = "legend small";
  const zones = [["low", lo, threshold], ["medium", threshold, high], ["high", high, hi]];
  for (const [name, a, b] of zones) {
    if (b - a <= 1e-9) continue;
    const zone = document.createElement("div");
    zone.className = `zone zone-${name}`;
    zone.style.flex = `${b - a} 1 0`;
    track.append(zone);
    legend.append(legendItem(`key zone-${name}`, t(`level_${name}`)));
  }
  const marker = document.createElement("div");
  marker.className = "gauge-marker";
  marker.style.left = `${pos(z)}%`;
  container.append(track, marker, legend);
}

/** A colour key and its name, kept together on one line. */
function legendItem(keyClass, text) {
  const item = document.createElement("span");
  item.className = "legend-item";
  const key = document.createElement("span");
  key.className = keyClass;
  key.setAttribute("aria-hidden", "true");
  const label = document.createElement("span");
  label.textContent = text;
  item.append(key, label);
  return item;
}

function cell(row, text, tag = "td") {
  const c = document.createElement(tag);
  c.textContent = text;
  row.append(c);
  return c;
}

/** Expert view: waveform, every sound event, every contribution, every number. */
function renderDetails(container, last) {
  const { result, samples16k, answers } = last;
  const { cfg, fusion, audioOnly } = state.models;
  const s = cfg.signal;
  container.replaceChildren();

  // 1) waveform with the sound events
  const h = document.createElement("h4");
  h.textContent = t("det_waveform");
  const canvas = document.createElement("canvas");
  canvas.className = "waveform";
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", t("det_waveform"));
  const legend = document.createElement("p");
  legend.className = "legend small";
  legend.append(legendItem("key key-cough", t("legend_cough")), legendItem("key key-other", t("legend_other")));
  container.append(h, canvas, legend);
  const accepted = new Set(result.accepted || []);
  requestAnimationFrame(() => drawWaveform(canvas, samples16k, result.onsets || [], accepted, s));

  // 2) events table
  if (result.onsets?.length) {
    const table = document.createElement("table");
    table.className = "table numeric";
    const cap = document.createElement("caption");
    cap.textContent = t("det_events");
    table.append(cap);
    const head = table.createTHead().insertRow();
    ["#", t("col_time"), t("col_snr"), t("col_det"), t("col_cough"), t("col_tb")].forEach((x) => cell(head, x, "th"));
    const body = table.createTBody();
    const tbByEvent = new Map((result.accepted || []).map((k, j) => [k, result.tbLogits?.[j]]));
    result.onsets.forEach((onset, k) => {
      const row = body.insertRow();
      cell(row, String(k + 1));
      cell(row, fmt(onset / s.SAMPLE_RATE, 2));
      cell(row, fmt(result.events[k].snrDb, 1));
      cell(row, fmt(result.detectorLogits[k], 2));
      cell(row, accepted.has(k) ? t("yes_short") : t("no_short"));
      const tb = tbByEvent.get(k);
      cell(row, tb === undefined ? "—" : fmt(tb, 2));
    });
    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    wrap.append(table);
    const tnote = document.createElement("p");
    tnote.className = "small";
    tnote.textContent = t("det_events_note");
    container.append(wrap, tnote);
  }

  if (result.status !== "ok") return;

  // 3) contributions of every feature (diverging bars)
  const spec = result.model === "fusion" ? fusion : audioOnly;
  const h2 = document.createElement("h4");
  h2.textContent = t("det_contrib");
  const note = document.createElement("p");
  note.className = "small";
  note.textContent = t("det_contrib_note");
  const chart = document.createElement("div");
  chart.className = "contrib";
  const maxAbs = Math.max(1e-9, ...result.contributions.map(([, p]) => Math.abs(p)));
  for (const [feature, part] of result.contributions) {
    const row = document.createElement("div");
    row.className = "contrib-row";
    const label = document.createElement("span");
    label.className = "c-label";
    label.textContent = feature === "audio_score" ? featureName(feature) : `${featureName(feature)}: ${describeAnswer(feature, answers?.[feature])}`;
    const track = document.createElement("span");
    track.className = "c-track";
    const bar = document.createElement("span");
    bar.className = `c-bar ${part >= 0 ? "up" : "down"}`;
    const width = (Math.abs(part) / maxAbs) * 50;
    bar.style.width = `${width}%`;
    bar.style.left = part >= 0 ? "50%" : `${50 - width}%`;
    track.append(bar);
    const value = document.createElement("span");
    value.className = "c-val";
    value.textContent = `${part >= 0 ? "+" : "−"}${fmt(Math.abs(part), 2)}`;
    row.append(label, track, value);
    chart.append(row);
  }
  container.append(h2, note, chart);

  // 4) the numbers
  const h3 = document.createElement("h4");
  h3.textContent = t("det_numbers");
  const dl = document.createElement("dl");
  dl.className = "facts";
  const fact = (k, v) => {
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    dl.append(dt, dd);
  };
  fact(t("det_intercept"), fmt(spec.intercept, 3));
  fact(t("det_audio_score"), fmt(result.audioScore, 3));
  fact(t("det_risk_logit"), fmt(result.riskLogit, 3));
  fact(t("det_threshold"), fmt(result.thresholdLogit, 3));
  fact(t("det_high"), fmt(result.highRiskLogit, 3));
  fact(t("det_probability"), `${fmt(result.riskProbability * 100, 1)} %`);
  fact(t("det_noise"), `${fmt(result.noiseDb, 1)} dBFS`);
  const pnote = document.createElement("p");
  pnote.className = "small";
  pnote.textContent = t("det_probability_note");
  container.append(h3, dl, pnote);

  // 5) save the exact 16 kHz signal that was analysed
  const save = document.createElement("button");
  save.className = "btn btn-secondary";
  save.textContent = t("btn_save_wav");
  save.addEventListener("click", () => {
    download(new Blob([encodeWav(samples16k, s.SAMPLE_RATE)], { type: "audio/wav" }), `tynys-${stamp()}.wav`);
  });
  const saveNote = document.createElement("p");
  saveNote.className = "small mono";
  saveNote.textContent = t("det_save_note");
  container.append(save, saveNote);
}

function renderError() {
  const { result } = state.last;
  const s = state.models.cfg.signal;
  const text = {
    too_loud: () => t("err_too_loud"),
    no_sound: () => t("err_no_sound"),
    not_enough_coughs: () => t("err_not_enough", { n: result.nCoughs, min: s.MIN_VALID_COUGHS }),
  }[result.status];
  $("#error-text").textContent = text ? text() : t("err_generic", { error: result.status });
  const details = $("#error-details");
  details.replaceChildren();
  if (result.status === "not_enough_coughs") renderDetails(details, state.last);
}

// ---------------------------------------------------------------------------
// Log and About
// ---------------------------------------------------------------------------
function renderLog() {
  const log = loadLog();
  const ok = log.filter((e) => e.status === "ok");
  $("#log-summary").textContent = log.length
    ? t("log_summary", { n: ok.length, r: ok.filter((e) => e.refer === 1).length })
    : t("log_empty");
  const table = $("#log-table");
  table.replaceChildren();
  if (!log.length) return;
  const head = table.createTHead().insertRow();
  [t("col_when"), t("col_result"), t("col_model"), t("col_coughs")].forEach((x) => cell(head, x, "th"));
  const body = table.createTBody();
  for (const e of log.slice(-100).reverse()) {
    const row = body.insertRow();
    cell(row, new Date(e.time).toLocaleString(getLang() === "en" ? "en-GB" : getLang() === "kk" ? "kk-KZ" : "ru-RU"));
    cell(row, e.status === "ok" ? t(`level_${e.level}`) : e.status);
    cell(row, e.model === "fusion" ? t("model_fusion").replace(/^.*?:\s*/, "") : e.model ? t("model_audio_only").replace(/^.*?:\s*/, "") : "—");
    cell(row, String(e.n_coughs));
  }
}

let clearArmed = false;
$("#btn-log").addEventListener("click", () => { renderLog(); show("log"); });
$("#btn-log-export").addEventListener("click", () => {
  download(new Blob([logToCsv(loadLog())], { type: "text/csv" }), `tynys-log-${stamp()}.csv`);
});
$("#btn-log-clear").addEventListener("click", (e) => {
  if (!clearArmed) {                  // two taps instead of a pop-up dialog
    clearArmed = true;
    e.target.textContent = t("btn_clear_confirm");
    setTimeout(() => { clearArmed = false; e.target.textContent = t("btn_clear"); }, 4000);
    return;
  }
  clearArmed = false;
  clearLog();
  e.target.textContent = t("btn_clear");
  renderLog();
});

function renderAbout() {
  const dl = $("#about-models");
  dl.replaceChildren();
  if (!state.models) return;
  const { cfg, fusion } = state.models;
  const fact = (k, v) => {
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    dl.append(dt, dd);
  };
  fact(t("about_version"), cfg.model_version);
  fact(t("about_exported"), cfg.exported_utc);
  if (cfg.note) fact(t("about_note"), cfg.note);
  fact(t("about_trained_on"), (cfg.tb_model.trained_on || []).join(", ") || "—");
  fact(t("about_trained_detector"), (cfg.detector.trained_on || []).join(", ") || "—");
  const se = fusion.oof_sensitivity;
  const sp = fusion.oof_specificity;
  fact(t("about_oof"), typeof se === "number" && typeof sp === "number"
    ? `${fmt(se * 100, 0)} % / ${fmt(sp * 100, 0)} %`
    : t("about_pending"));
}
$("#btn-about").addEventListener("click", () => { renderAbout(); show("about"); });

start();
