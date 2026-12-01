// Renders app/icons/icon.svg to the PNG sizes that phones need for "Add to
// home screen". Run once after changing the SVG:  node scripts/make_icons.mjs
import { createRequire } from "node:module";
import { readFile } from "node:fs/promises";

const require = createRequire(import.meta.url);
const { chromium } = require("playwright");
const dir = new URL("../app/icons/", import.meta.url);
const svg = await readFile(new URL("icon.svg", dir), "utf8");

const browser = await chromium.launch();
const page = await browser.newPage();
async function render(size, file, padding = 0) {
  await page.setViewportSize({ width: size, height: size });
  // "maskable" icons need a safe zone: the phone may cut the corners off
  const inner = size - 2 * padding;
  await page.setContent(`<html><body style="margin:0;background:${padding ? "#0f766e" : "transparent"}">
    <div style="padding:${padding}px">${svg.replace("<svg ", `<svg width="${inner}" height="${inner}" `)}</div></body></html>`);
  await page.screenshot({ path: new URL(file, dir).pathname, omitBackground: !padding });
}
await render(192, "icon-192.png");
await render(512, "icon-512.png");
await render(512, "icon-maskable-512.png", 56);
await browser.close();
console.log("icons written");
