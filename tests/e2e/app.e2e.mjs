// Browser test of the real app (headless Chromium, via Playwright):
//   1. the app loads its models under the strict security policy, no errors;
//   2. "sample recording" in the BROWSER gives the same numbers as PYTHON
//      (tynys.pipeline) on the same file: same events, logits within 1e-4;
//   3. the whole flow with a (fake) microphone: consent -> questions ->
//      recording stops by itself -> result;
//   4. after the first visit the app also starts with the network switched off.
//
// Run:  node tests/e2e/app.e2e.mjs        (needs: npm install, python env)

import { createRequire } from "node:module";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { startServer } from "../../scripts/serve.mjs";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const SAMPLE = `${ROOT}app/samples/sample.wav`;
const PYTHON = process.env.PYTHON || "python";
const PORT = 8765;

function pythonResult() {
  const out = execFileSync(PYTHON, ["-m", "tynys.pipeline", SAMPLE, "--models", "app/models"], { cwd: ROOT });
  return JSON.parse(out.toString());
}

function close(a, b, tol, what) {
  assert.equal(a.length, b.length, `${what}: length`);
  a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) <= tol, `${what}[${i}]: ${v} vs ${b[i]}`));
}

const server = await startServer({ port: PORT, root: `${ROOT}app` });
const browser = await chromium.launch({
  args: [
    "--use-fake-ui-for-media-stream",          // allow the microphone without a prompt
    "--use-fake-device-for-media-stream",
    `--use-file-for-fake-audio-capture=${SAMPLE}`,
  ],
});
let failures = 0;
async function test(name, fn) {
  const context = await browser.newContext({ viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
  const page = await context.newPage();
  const problems = [];
  page.on("console", (m) => { if (m.type() === "error") problems.push(m.text()); });
  page.on("pageerror", (e) => problems.push(e.message));
  try {
    await fn(page, context);
    assert.deepEqual(problems, [], "browser console errors");
    console.log(`ok   ${name}`);
  } catch (err) {
    failures++;
    console.log(`FAIL ${name}\n     ${err.message}`);
  } finally {
    await context.close();
  }
}

const ready = (page) => page.waitForFunction(() => window.__tynysReady === true, null, { timeout: 30_000 });

await test("loads models under the content security policy", async (page) => {
  await page.goto(`http://127.0.0.1:${PORT}/`);
  await ready(page);
  assert.equal(await page.isDisabled("#btn-new"), false);
  // the yellow DEMO banner is visible exactly when the models are demo models
  const cfg = JSON.parse(readFileSync(new URL("../../app/models/pipeline_config.json", import.meta.url), "utf8"));
  assert.equal(await page.isVisible("#demo-banner"), /SYNTHETIC|DEMO/i.test(cfg.note || ""));
});

await test("browser result = Python result on the same recording", async (page) => {
  const py = pythonResult();
  await page.goto(`http://127.0.0.1:${PORT}/`);
  await ready(page);
  await page.click("#btn-sample");
  await page.waitForFunction(() => window.__tynysLastResult, null, { timeout: 30_000 });
  const js = await page.evaluate(() => window.__tynysLastResult);
  assert.equal(js.status, py.status);
  assert.deepEqual(js.onsets, py.onsets, "event onsets");
  assert.deepEqual(js.accepted, py.accepted, "accepted coughs");
  assert.ok(Math.abs(js.noiseDb - py.noise_db) < 1e-6, "noise level");
  close(js.detectorLogits, py.detector_logits, 1e-4, "detector logits");
  close(js.tbLogits, py.tb_logits, 1e-4, "TB logits");
  assert.ok(Math.abs(js.riskLogit - py.risk_logit) < 1e-4, "risk logit");
  assert.equal(js.level, py.level);
  assert.equal(js.model, py.model);
});

await test("full flow with the microphone stops by itself and shows a result", async (page) => {
  await page.goto(`http://127.0.0.1:${PORT}/`);
  await ready(page);
  await page.click("#btn-new");
  await page.check("#consent-check");
  await page.click("#btn-consent-next");
  await page.fill("#q-age", "45");
  await page.click('label[for="q-sex_male-0"]');
  await page.fill("#q-weight", "52");
  await page.fill("#q-height", "172");
  // The app asks exactly the trained fusion model's features, so answer every
  // yes/no question that model lists (the Zambia model has more than 8).
  const asked = JSON.parse(readFileSync(`${ROOT}app/models/fusion_model.json`, "utf8")).features
    .filter((f) => f !== "audio_score");
  const special = ["age", "sex_male", "bmi", "cough_weeks"];
  for (const f of asked.filter((f) => !special.includes(f))) await page.click(`label[for="q-${f}-0"]`);
  await page.click('label[for="q-cough_weeks-2"]');
  assert.match(await page.textContent("#q-progress"), new RegExp(`\\b${asked.length}\\b`));
  assert.equal(await page.getAttribute("#q-model", "data-model"), "fusion");
  await page.click("#btn-q-next");
  await page.click("#btn-rec");
  await page.waitForFunction(() => window.__tynysLastResult, null, { timeout: 40_000 });
  const r = await page.evaluate(() => window.__tynysLastResult);
  assert.ok(["ok", "not_enough_coughs"].includes(r.status), `status ${r.status}`);
  if (r.status === "ok") assert.equal(r.model, "fusion");
});

await test("works offline after the first visit", async (page, context) => {
  await page.goto(`http://127.0.0.1:${PORT}/`);
  await ready(page);
  await page.evaluate(() => navigator.serviceWorker.ready);
  await page.waitForSelector("#offline-status:not([hidden])", { timeout: 30_000 });
  await context.setOffline(true);
  await page.reload();
  await ready(page);
  await page.click("#btn-sample");
  await page.waitForFunction(() => window.__tynysLastResult, null, { timeout: 30_000 });
});

await browser.close();
server.close();
if (failures) {
  console.log(`${failures} browser test(s) failed`);
  process.exit(1);
}
console.log("all browser tests passed");
