#!/usr/bin/env node
// Compare two sets of `bench:frame --screenshots` captures.
//
// Usage: node packages/renderer/scripts/screenshot-diff.mjs <dir>
//   [--before before] [--after after] [--gain 8]
//
// For every `<dir>/<before>-<rest>.png` with a matching `<dir>/<after>-<rest>.png`
// it prints the RGBA8 step difference statistics (max / mean of the per-pixel
// max channel delta, the fraction of pixels above 1, 2 and 8 steps) as a
// Markdown table plus one JSON line, and writes an amplified heat map
// `<dir>/diff-<rest>.png` (the delta times --gain in red over a dimmed copy
// of the before image).

import { readdir, readFile, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { decodePng, diffImages, encodePng } from "./bench/lib/png.mjs";

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const index = args.indexOf(name);
  return index === -1 ? fallback : args[index + 1];
};
const dir = resolve(args.find((a, i) => !a.startsWith("--") && !(i > 0 && args[i - 1].startsWith("--"))) ?? ".");
const before = flag("--before", "before");
const after = flag("--after", "after");
const gain = Number(flag("--gain", "8"));

const files = (await readdir(dir)).filter((f) => f.startsWith(`${before}-`) && f.endsWith(".png")).sort();
const rows = [];
for (const file of files) {
  const rest = file.slice(before.length + 1, -4);
  const afterFile = `${after}-${rest}.png`;
  let b;
  try {
    b = decodePng(await readFile(join(dir, afterFile)));
  } catch {
    continue;
  }
  const a = decodePng(await readFile(join(dir, file)));
  const { stats, heat } = diffImages(a, b, { gain });
  await writeFile(join(dir, `diff-${rest}.png`), encodePng(heat));
  rows.push({ image: rest, ...stats });
}
const pct = (v) => `${(v * 100).toFixed(3)}%`;
console.log("| image | size | max step | mean step | > 1 step | > 2 steps | > 8 steps |");
console.log("|---|---|---|---|---|---|---|");
for (const r of rows) {
  console.log(
    `| ${r.image} | ${r.width}×${r.height} | ${r.maxDelta} | ${r.meanDelta.toFixed(4)} | ${pct(r.fractionOver1)} | ${pct(r.fractionOver2)} | ${pct(r.fractionOver8)} |`,
  );
}
console.log(`UKIBORI_SCREENSHOT_DIFF ${JSON.stringify(rows)}`);
