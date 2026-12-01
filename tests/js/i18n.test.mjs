// Every text exists in Kazakh, Russian and English, with the same placeholders.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { ALL_TEXT, LANGS } from "../../app/js/i18n.js";

test("every key has all three languages", () => {
  for (const [key, entry] of Object.entries(ALL_TEXT)) {
    for (const lang of Object.keys(LANGS)) {
      assert.ok(typeof entry[lang] === "string" && entry[lang].trim(), `${key}.${lang} is missing`);
    }
  }
});

test("placeholders are the same in every language", () => {
  const names = (s) => [...s.matchAll(/\{(\w+)\}/g)].map((m) => m[1]).sort().join(",");
  for (const [key, entry] of Object.entries(ALL_TEXT)) {
    assert.equal(names(entry.kk), names(entry.en), `${key}: kk placeholders`);
    assert.equal(names(entry.ru), names(entry.en), `${key}: ru placeholders`);
  }
});

test("every key used in the app exists", () => {
  const appDir = new URL("../../app/", import.meta.url);
  const html = readFileSync(new URL("index.html", appDir), "utf8");
  const used = new Set([...html.matchAll(/data-i18n(?:-aria)?="(\w+)"/g)].map((m) => m[1]));
  for (const file of readdirSync(new URL("js/", appDir)).filter((f) => f !== "i18n.js")) {
    const js = readFileSync(new URL(`js/${file}`, appDir), "utf8");
    for (const m of js.matchAll(/\bt\("(\w+)"/g)) used.add(m[1]);
  }
  for (const key of used) assert.ok(key in ALL_TEXT, `missing text: ${key}`);
});
