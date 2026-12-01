// The clinical questions.
//
// The app does not have a fixed list of questions: it asks exactly the
// features that the trained fusion model uses (fusion_model.json "features").
// If the training data did not record a question, the model does not use it
// and the app does not ask it. Each feature below says how to ask it and how
// to turn the answer into the number the model was trained with (the same
// coding as the dataset adapters in tynys/adapters/).

import { t, fmt } from "./i18n.js";

const YES_NO = [["yes", 1], ["no", 0]];

export const QUESTIONS = {
  age: { kind: "number", unit: "unit_years", min: 5, max: 110 },
  sex_male: { kind: "choice", options: [["male", 1], ["female", 0]] },
  bmi: { kind: "bmi" },                                   // asked as weight + height
  cough_weeks: {                                          // same coding as adapters/zambia.py
    kind: "choice",
    options: [["weeks_lt1", 0.5], ["weeks_1_2", 1.5], ["weeks_3_4", 3.5], ["weeks_gt4", 6.0]],
  },
  haemoptysis: { kind: "choice", options: YES_NO },
  fever: { kind: "choice", options: YES_NO },
  night_sweats: { kind: "choice", options: YES_NO },
  weight_loss: { kind: "choice", options: YES_NO },
  chest_pain: { kind: "choice", options: YES_NO },
  short_breath: { kind: "choice", options: YES_NO },
  prev_tb: { kind: "choice", options: YES_NO },
  smoker: { kind: "choice", options: YES_NO },
};

const BMI_LIMITS = [10, 60];       // the adapters drop values outside this range too

/** Questions to ask = features of the fusion model that we know how to ask. */
export function questionList(fusionSpec) {
  return fusionSpec.features.filter((f) => f !== "audio_score" && QUESTIONS[f]);
}

/** BMI from weight (kg) and height (cm), or null if they are missing or implausible. */
export function bmiFrom(weightKg, heightCm) {
  if (!(weightKg > 0) || !(heightCm > 0)) return null;
  const bmi = weightKg / (heightCm / 100) ** 2;
  return bmi >= BMI_LIMITS[0] && bmi <= BMI_LIMITS[1] ? bmi : null;
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  for (const child of children) node.append(child);
  return node;
}

function choiceField(feature, options) {
  const fieldset = el("fieldset", { class: "q", "data-feature": feature });
  fieldset.append(el("legend", { text: t(`f_${feature}`) }));
  const group = el("div", { class: "segmented" });
  const all = [...options, ["unknown", ""]];
  all.forEach(([labelKey, value], i) => {
    const id = `q-${feature}-${i}`;
    const input = el("input", { type: "radio", name: `q-${feature}`, id, value: String(value) });
    if (labelKey === "unknown") input.checked = true;
    group.append(input, el("label", { for: id, text: t(labelKey) }));
  });
  fieldset.append(group);
  return fieldset;
}

function numberInput(id, unitKey, min, max, step = "1") {
  const wrap = el("div", { class: "number" });
  const input = el("input", {
    type: "number", id, inputmode: "decimal", min: String(min), max: String(max), step, autocomplete: "off",
  });
  wrap.append(input, el("span", { class: "unit", text: t(unitKey) }));
  return wrap;
}

function numberField(feature, spec) {
  const fieldset = el("fieldset", { class: "q", "data-feature": feature });
  const id = `q-${feature}`;
  fieldset.append(el("legend", {}, [el("label", { for: id, text: t(`f_${feature}`) })]));
  fieldset.append(numberInput(id, spec.unit, spec.min, spec.max));
  return fieldset;
}

function bmiField() {
  const fieldset = el("fieldset", { class: "q", "data-feature": "bmi" });
  fieldset.append(el("legend", { text: t("f_bmi") }));
  const row = el("div", { class: "pair" });
  const w = el("div", {}, [el("label", { for: "q-weight", text: t("f_weight") }), numberInput("q-weight", "unit_kg", 20, 250, "0.1")]);
  const h = el("div", {}, [el("label", { for: "q-height", text: t("f_height") }), numberInput("q-height", "unit_cm", 100, 230)]);
  row.append(w, h);
  fieldset.append(row, el("p", { class: "bmi-out", "aria-live": "polite" }));
  return fieldset;
}

/** Build the form for the given features inside `container`. */
export function renderQuestions(container, features) {
  container.replaceChildren();
  for (const f of features) {
    const spec = QUESTIONS[f];
    if (spec.kind === "choice") container.append(choiceField(f, spec.options));
    else if (spec.kind === "number") container.append(numberField(f, spec));
    else if (spec.kind === "bmi") container.append(bmiField());
  }
}

function numberValue(input, min, max) {
  if (!input || input.value.trim() === "") return null;
  const v = Number(input.value.replace(",", "."));
  return Number.isFinite(v) && v >= min && v <= max ? v : NaN;   // NaN = typed but invalid
}

/** Read the form: {feature: number | null}. Also marks invalid inputs. */
export function readAnswers(container, features) {
  const answers = {};
  for (const f of features) {
    const spec = QUESTIONS[f];
    if (spec.kind === "choice") {
      const checked = container.querySelector(`input[name="q-${f}"]:checked`);
      answers[f] = checked && checked.value !== "" ? Number(checked.value) : null;
    } else if (spec.kind === "number") {
      const input = container.querySelector(`#q-${f}`);
      const v = numberValue(input, spec.min, spec.max);
      input.setCustomValidity(Number.isNaN(v) ? t("check_number") : "");
      answers[f] = Number.isNaN(v) ? null : v;
    } else if (spec.kind === "bmi") {
      const wInput = container.querySelector("#q-weight");
      const hInput = container.querySelector("#q-height");
      const w = numberValue(wInput, 20, 250);
      const h = numberValue(hInput, 100, 230);
      wInput.setCustomValidity(Number.isNaN(w) ? t("check_number") : "");
      hInput.setCustomValidity(Number.isNaN(h) ? t("check_number") : "");
      const bmi = bmiFrom(w, h);
      answers.bmi = bmi;
      const out = container.querySelector(".bmi-out");
      if (out) out.textContent = bmi === null ? "" : t("bmi_value", { bmi: fmt(bmi, 1) });
    }
  }
  return answers;
}

/** Human-readable value of an answer, for the "Why?" list. */
export function describeAnswer(feature, value) {
  if (value === null || value === undefined || Number.isNaN(value)) return t("unknown").toLowerCase();
  const spec = QUESTIONS[feature];
  if (!spec) return fmt(value, 2);
  if (feature === "bmi") return fmt(value, 1);
  if (spec.kind === "number") return fmt(value, 0);
  const option = spec.options.find(([, v]) => v === value);
  if (!option) return fmt(value, 1);
  return t(option[0] === "yes" ? "yes_short" : option[0] === "no" ? "no_short" : option[0]).toLowerCase();
}
