// Screenshots of the real app for the documentation and the video plan.
//
//     node scripts/screenshots.mjs [en|ru|kk ...]     -> docs/screenshots/<lang>-*.png
//
// The microphone is simulated with app/samples/sample.wav, so the pictures are
// reproducible. Run it again after training the real models: the demo banner
// disappears and the result screens show the real model.

import { createRequire } from "node:module";
import { mkdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { startServer } from "./serve.mjs";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const ROOT = fileURLToPath(new URL("..", import.meta.url));
const OUT = `${ROOT}docs/screenshots`;
const PORT = 8766;
const langs = process.argv.slice(2).length ? process.argv.slice(2) : ["en", "kk", "ru"];

await mkdir(OUT, { recursive: true });
const server = await startServer({ port: PORT, root: `${ROOT}app` });
const browser = await chromium.launch({
  args: [
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    `--use-file-for-fake-audio-capture=${ROOT}app/samples/sample.wav`,
  ],
});

async function shoot(page, lang, name, fullPage = false) {
  await page.waitForTimeout(250);
  await page.screenshot({ path: `${OUT}/${lang}-${name}.png`, fullPage });
  console.log(`${lang}-${name}.png`);
}

for (const lang of langs) {
  const context = await browser.newContext({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
    reducedMotion: "reduce",
    locale: { en: "en-GB", ru: "ru-RU", kk: "kk-KZ" }[lang],
  });
  const page = await context.newPage();
  await page.goto(`http://127.0.0.1:${PORT}/`);
  await page.evaluate((l) => localStorage.setItem("tynys.lang", l), lang);
  await page.reload();
  await page.waitForFunction(() => window.__tynysReady === true, null, { timeout: 30_000 });
  await shoot(page, lang, "1-home");

  await page.click("#btn-new");
  await page.check("#consent-check");
  await shoot(page, lang, "2-consent");

  await page.click("#btn-consent-next");
  await page.fill("#q-age", "34");
  await page.click('label[for="q-sex_male-0"]');
  await page.fill("#q-weight", "51");
  await page.fill("#q-height", "170");
  await page.click('label[for="q-cough_weeks-2"]');
  await page.click('label[for="q-haemoptysis-1"]');
  await page.click('label[for="q-fever-0"]');
  await page.click('label[for="q-night_sweats-0"]');
  await page.click('label[for="q-weight_loss-0"]');
  // The Zambia model asks 12 questions. Answer the remaining ones too, because
  // with fewer than 75 % answered the app falls back to the cough-only model.
  for (const f of ["chest_pain", "short_breath", "prev_tb", "smoker"]) {
    const no = page.locator(`label[for="q-${f}-1"]`);
    if (await no.count()) await no.click();
  }
  await shoot(page, lang, "3-questions");

  await page.click("#btn-q-next");
  await page.click("#btn-rec");
  await page.waitForFunction(() => document.querySelectorAll("#rec-dots .on").length >= 2, null, { timeout: 20_000 });
  await shoot(page, lang, "4-recording");

  await page.waitForFunction(() => window.__tynysLastResult, null, { timeout: 40_000 });
  await shoot(page, lang, "5-result");
  if (await page.isVisible("#details summary")) {
    await page.click("#details summary");
    await page.waitForTimeout(400);
    await page.locator("#details").screenshot({ path: `${OUT}/${lang}-6-details.png` });
    console.log(`${lang}-6-details.png`);
    // two close-ups for the documentation: the sounds found, and the reasons
    const boxes = await page.evaluate(() => {
      const root = document.querySelector("#details");
      const R = root.getBoundingClientRect();
      const [h1, h2] = root.querySelectorAll("h4");
      const tableNote = root.querySelector(".table-wrap + p") || root.querySelector(".table-wrap") || h1;
      const contrib = root.querySelector(".contrib") || h2;
      const span = (a, b) => ({
        x: R.left + window.scrollX, width: R.width,
        y: a.getBoundingClientRect().top + window.scrollY - 10,
        height: b.getBoundingClientRect().bottom - a.getBoundingClientRect().top + 20,
      });
      return { sounds: span(h1, tableNote), reasons: span(h2, contrib) };
    });
    await page.screenshot({ path: `${OUT}/${lang}-6a-sounds.png`, clip: boxes.sounds, fullPage: true });
    await page.screenshot({ path: `${OUT}/${lang}-6b-reasons.png`, clip: boxes.reasons, fullPage: true });
    console.log(`${lang}-6a-sounds.png, ${lang}-6b-reasons.png`);
  }
  await page.goto(`http://127.0.0.1:${PORT}/`);
  await page.waitForFunction(() => window.__tynysReady === true, null, { timeout: 30_000 });
  await page.click("#btn-about");
  await shoot(page, lang, "7-about");
  await context.close();
}

await browser.close();
server.close();
