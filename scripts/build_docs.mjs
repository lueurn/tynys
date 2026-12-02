// Builds the competition documentation and the printable forms as PDF.
//
//     node scripts/build_docs.mjs
//
// Inputs
//   docs/source/documentation.html   text, layout and placeholders
//   docs/source/figures/*.svg         diagrams (inlined into the page)
//   docs/results.json                 numbers measured by `python -m tynys.report`
//   docs/manual_results.json          (optional) numbers measured by hand, e.g.
//                                     {"device": {"phone_seconds": 0.9},
//                                      "usability": {"n": 9, "success": 0.89, "median_seconds": 74, "sus": 81.5}}
// Outputs
//   docs/Tynys_Documentation.pdf
//   docs/forms/pdf/usability_test_{en,ru,kk}.pdf
//
// Every number comes from the JSON files. A missing number is printed as
// "PENDING"; results of a SYNTHETIC run are refused.

import { createRequire } from "node:module";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync, unlinkSync } from "node:fs";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const ROOT = fileURLToPath(new URL("..", import.meta.url));
const SRC = `${ROOT}docs/source`;
const OUT_PDF = `${ROOT}docs/Tynys_Documentation.pdf`;

function readJson(path) {
  return existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : {};
}

// ---------------------------------------------------------------- results
const measured = readJson(`${ROOT}docs/results.json`);
if (measured.synthetic) {
  console.warn("docs/results.json comes from SYNTHETIC data: its numbers are NOT used.");
  for (const key of Object.keys(measured)) delete measured[key];
}
const manual = readJson(`${ROOT}docs/manual_results.json`);
const results = { ...measured, ...manual, build: { date: new Date().toISOString().slice(0, 10) } };

// ---------------------------------------------------------------- page
let html = readFileSync(`${SRC}/documentation.html`, "utf8");
html = html.replace(/<figure data-svg="([^"]+)"><\/figure>/g, (_, file) => {
  const svg = readFileSync(`${SRC}/${file}`, "utf8");
  return `<figure>${svg}</figure>`;
});
const ASSEMBLED = `${SRC}/_assembled.html`;        // next to style.css so relative links work
writeFileSync(ASSEMBLED, html);

/** Runs inside the page: fills every placeholder from `results`. */
function fill(results) {
  const get = (path) => path.split("/").reduce((v, k) => (v == null ? undefined : v[k]), results);
  const fmt = {
    auc: (v) => v.toFixed(2),
    ci: (v) => `${v[0].toFixed(2)}–${v[1].toFixed(2)}`,
    pct: (v) => `${(v * 100).toFixed(v < 0.1 ? 1 : 0)} %`,
    int: (v) => Math.round(v).toLocaleString("en-US"),
    n1: (v) => v.toFixed(1),
    s: (v) => `${v.toFixed(1)} s`,
    yesno: (v) => (v ? "yes" : "no"),
    w: (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2),   // a weight, with its sign
    p: (v) => (v < 0.001 ? "< 0.001" : v.toFixed(v < 0.01 ? 3 : 2)),       // a p-value
  };
  let pending = 0;
  for (const el of document.querySelectorAll("[data-r]")) {
    const value = get(el.dataset.r);
    const format = fmt[el.dataset.f] || String;
    if (value === undefined || value === null || (typeof value === "number" && Number.isNaN(value))) {
      if (el.hasAttribute("data-optional")) { el.textContent = ""; continue; }   // e.g. a CI next to a PENDING value
      el.innerHTML = '<span class="pending">PENDING</span>';
      pending += 1;
    } else {
      el.textContent = format(value);
      el.classList.add("measured");
    }
  }
  for (const el of document.querySelectorAll("[data-show-if]")) if (get(el.dataset.showIf) === undefined) el.remove();
  for (const el of document.querySelectorAll("[data-hide-if]")) if (get(el.dataset.hideIf) !== undefined) el.remove();
  const abstract = document.querySelector("#abstract")?.textContent.trim().split(/\s+/).length || 0;
  return { pending, todo: document.querySelectorAll(".todo").length, abstractWords: abstract };
}

const FOOTER = `<div style="width:100%; font: 7pt Inter, Arial, sans-serif; color:#7a7f85; padding:0 16mm;
  display:flex; justify-content:space-between"><span>Tynys · INFOMATRIX-ASIA 2027 · AI Solutions</span>
  <span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>`;

function countPages(pdf) {
  return (pdf.toString("latin1").match(/\/Type\s*\/Page[^s]/g) || []).length;
}

const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.goto(`file://${ASSEMBLED}`, { waitUntil: "load" });
  await page.evaluate(() => document.fonts.ready);
  const info = await page.evaluate(fill, results);
  const pdfOptions = {
    printBackground: true, preferCSSPageSize: true, displayHeaderFooter: true,
    headerTemplate: "<span></span>", footerTemplate: FOOTER,
  };
  const full = await page.pdf({ ...pdfOptions, path: OUT_PDF });
  const total = countPages(full);
  // pages without the appendices = title page + body
  await page.evaluate(() => document.querySelector("section.page:last-of-type").remove());
  const body = countPages(await page.pdf(pdfOptions)) - 1;

  console.log(`docs/Tynys_Documentation.pdf: ${total} pages = title + ${body} body pages + ${total - body - 1} appendix pages`);
  if (body < 5 || body > 10) console.warn(`WARNING: the rules ask for 5-10 body pages, this has ${body}.`);
  console.log(`abstract: ${info.abstractWords} words${info.abstractWords > 150 ? "  <- WARNING: the limit is 150" : ""}`);
  if (info.pending) console.log(`${info.pending} numbers are still PENDING (not measured yet).`);
  if (info.todo) console.warn(`WARNING: ${info.todo} highlighted fields (names, links) must be filled in docs/source/documentation.html.`);

  // printable forms for the usability test
  mkdirSync(`${ROOT}docs/forms/pdf`, { recursive: true });
  for (const file of readdirSync(`${ROOT}docs/forms`).filter((f) => f.endsWith(".html"))) {
    await page.goto(`file://${ROOT}docs/forms/${file}`, { waitUntil: "load" });
    await page.pdf({ path: `${ROOT}docs/forms/pdf/${file.replace(".html", ".pdf")}`, printBackground: true, preferCSSPageSize: true });
    console.log(`docs/forms/pdf/${file.replace(".html", ".pdf")}`);
  }
} finally {
  await browser.close();
  if (existsSync(ASSEMBLED)) unlinkSync(ASSEMBLED);
}
