#!/usr/bin/env node
// Frame benchmark (npm run bench:frame): the demo hero roughs (A / B) in a
// FOREGROUND Chrome window, the light moved continuously like a pointer,
// per-stage GPU time (timestamp-query) and main-thread CPU time per frame.
//
//   1. builds the demo (production React, sources aliased) into a temp dir
//      and serves it on 127.0.0.1 (ephemeral port; never 5173)
//   2. launches Chrome with an isolated profile, WITH a window by default,
//      the WebGPU developer features (full-precision timestamps) and the
//      background/occlusion throttling switches off, so rAF runs at the
//      display rate even when the window is covered
//   3. per condition (variant a|b x dpr 1|2) loads `roughs.html?bench=1`
//      and runs two phases through the in-page drivers
//      (scripts/bench/frame-driver.mjs):
//        - interactive: one pointermove per rAF, normal scheduleRender path;
//          a `toplevel` Chrome trace measures the renderer main thread
//        - gpuOnly: the next move waits for the previous frame's GPU
//          timestamp result (no pipelining)
//   4. repeats the whole matrix --runs times (interleaved), pools the frames,
//      prints a Markdown report and ONE marker line
//      `UKIBORI_FRAME_BENCH <json summary>`, and writes
//      packages/renderer/bench-results/frame-<stamp>.{json,md} (+ frame-latest.*)
//
// Usage: node packages/renderer/scripts/bench-frame.mjs [--frames 240]
//   [--gpu-frames 120] [--warmup 30] [--runs 2] [--variants a,b] [--dprs 1,2]
//   [--headless] [--no-trace] [--keep-open] [--out <dir>]
//
// Screenshot mode (no timing): `--screenshots <dir> [--screenshot-prefix
// <name>] [--repo-root <checkout>]` renders every variant x dpr at the fixed
// light presets in SCREENSHOT_LIGHTS and saves
// `<dir>/<name>-<variant>-dpr<d>-<light>.png` (the stage, as the foreground
// window shows it). `--repo-root` builds the demo of another checkout (for
// example a `git worktree` of an older commit with this repository's
// node_modules linked in), so the same presets can be captured before and
// after a change; `scripts/screenshot-diff.mjs` compares two prefixes.

import { spawn, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { cpus, tmpdir } from "node:os";
import { dirname, extname, join, normalize, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { gitCommitSync, gitStatusPorcelain, isWorkingTreeDirty } from "./bench/lib/env-node.mjs";
import { describeEnvironmentInPage, runPhaseInPage, shotLightInPage, stressInPage, waitReadyInPage } from "./bench/frame-driver.mjs";
import {
  FRAME_BENCH_SCHEMA,
  formatMarkdown,
  mainThreadFromTrace,
  summarizePhase,
  throttleWarnings,
} from "./bench/lib/frame-bench.mjs";

const MARKER = "UKIBORI_FRAME_BENCH";
const MARKER_FAIL = "UKIBORI_FRAME_BENCH_FAIL";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const pkgRoot = resolve(scriptDir, "..");
const repoRoot = resolve(pkgRoot, "..", "..");
const demoRoot = join(repoRoot, "demo");

const args = process.argv.slice(2);
const flag = (name, fallback) => {
  const index = args.indexOf(name);
  return index === -1 ? fallback : args[index + 1];
};
const params = {
  frames: Number(flag("--frames", "240")),
  gpuFrames: Number(flag("--gpu-frames", "120")),
  warmup: Number(flag("--warmup", "30")),
  runs: Number(flag("--runs", "2")),
  variants: flag("--variants", "a,b").split(","),
  dprs: flag("--dprs", "1,2").split(",").map(Number),
  headless: args.includes("--headless"),
  trace: !args.includes("--no-trace"),
  viewport: { width: 1280, height: 800 },
};
const keepOpen = args.includes("--keep-open");
/**
 * Phase 3-2: `--tier full|medium|low` fixes the adaptive quality tier of
 * every frame (`?tier=`), `--adaptive off` disables adaptive quality.
 * Without either the page runs the default automatic mode.
 */
const fixedTier = flag("--tier", null);
const adaptiveFlag = flag("--adaptive", null);
if (fixedTier !== null && !["full", "medium", "low"].includes(fixedTier)) throw new Error(`--tier must be full|medium|low, got ${fixedTier}`);
/**
 * `--slowdown N` (1..16) emulates an N-times slower GPU: the page calls
 * `UkiboriDom.debugSetGpuRepeat(N)`, which encodes the shadow stage and the
 * composite pass N times per frame (same pixels, N-times the GPU time of the
 * stages a quality tier lightens).
 */
const slowdown = Number(flag("--slowdown", "1"));
const pageQuery = () =>
  `${fixedTier !== null ? `&tier=${fixedTier}` : ""}${adaptiveFlag === "off" ? "&adaptive=off" : ""}${slowdown > 1 ? `&slowdown=${slowdown}` : ""}`;
const outDir = resolve(flag("--out", join(pkgRoot, "bench-results")));
const screenshotDir = flag("--screenshots", null);
const screenshotPrefix = flag("--screenshot-prefix", "shot");
const buildRepoRoot = resolve(flag("--repo-root", repoRoot));

/**
 * Fixed light presets for the screenshot mode: stage-relative pointer
 * positions (u, v) in units of half the larger stage side (for A the light
 * xy is exactly (u, v) with z 0.32; for B the lamp sits at that point).
 * `grazing` is far enough off-stage that A's 420 px maxDistance truncates the
 * tallest peg's shadow (the window of the sweep is active).
 */
const stressMode = args.includes("--stress");
const SCREENSHOT_LIGHTS = [
  { name: "low", u: -1.0, v: -0.55 },
  { name: "high", u: 0.15, v: 0.1 },
  { name: "diagonal", u: 0.7, v: 0.7 },
  { name: "grazing", u: -2.6, v: 0.35 },
];

const CHROME = process.env.CHROME_PATH ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const CHROME_FLAGS = [
  ...(params.headless ? ["--headless=new"] : []),
  "--enable-unsafe-webgpu",
  // full-precision (non-quantized) timestamp queries
  "--enable-webgpu-developer-features",
  ...(process.platform === "darwin" ? ["--use-angle=metal"] : []),
  // keep rAF / timers at the display rate even if the window is covered
  "--disable-background-timer-throttling",
  "--disable-renderer-backgrounding",
  "--disable-backgrounding-occluded-windows",
  "--disable-features=CalculateNativeWinOcclusion",
  "--no-first-run",
  "--no-default-browser-check",
  "--disable-extensions",
  `--window-size=${params.viewport.width},${params.viewport.height + 120}`,
  "--window-position=40,40",
];

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".css": "text/css",
  ".map": "application/json",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".woff2": "font/woff2",
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function freePort() {
  const probe = createServer();
  await new Promise((r) => probe.listen(0, "127.0.0.1", r));
  const port = probe.address().port;
  await new Promise((r) => probe.close(r));
  return port;
}

function connectCdp(wsUrl) {
  const ws = new WebSocket(wsUrl);
  const ready = new Promise((ok, fail) => {
    ws.onopen = () => ok();
    ws.onerror = () => fail(new Error(`CDP websocket failed: ${wsUrl}`));
  });
  let nextId = 1;
  const pending = new Map();
  const listeners = new Set();
  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.id !== undefined && pending.has(message.id)) {
      pending.get(message.id)(message);
      pending.delete(message.id);
    }
    for (const listener of listeners) listener(message);
  };
  const send = (method, params = {}) =>
    new Promise((ok, fail) => {
      const id = nextId++;
      pending.set(id, (message) => (message.error ? fail(new Error(`${method}: ${message.error.message}`)) : ok(message.result)));
      ws.send(JSON.stringify({ id, method, params }));
    });
  return {
    ready,
    send,
    on: (listener) => listeners.add(listener),
    off: (listener) => listeners.delete(listener),
    close: () => {
      try {
        ws.close();
      } catch {
        // already closed
      }
    },
  };
}

/** Evaluate one self-contained driver function in the page and return its value. */
async function callInPage(cdp, fn, arg) {
  const response = await cdp.send("Runtime.evaluate", {
    expression: `(${fn.toString()})(${JSON.stringify(arg ?? {})})`,
    awaitPromise: true,
    returnByValue: true,
  });
  if (response.exceptionDetails) {
    const detail = response.exceptionDetails.exception?.description ?? response.exceptionDetails.text;
    throw new Error(`${fn.name} failed in page: ${detail}`);
  }
  return response.result.value;
}

async function buildDemo(tmp) {
  const out = join(tmp, "dist");
  const vite = join(repoRoot, "node_modules", ".bin", "vite");
  const result = spawnSync(vite, ["build", "--outDir", out, "--emptyOutDir", "--logLevel", "warn"], {
    cwd: buildRepoRoot === repoRoot ? demoRoot : join(buildRepoRoot, "demo"),
    stdio: ["ignore", "pipe", "pipe"],
    encoding: "utf8",
  });
  if (result.status !== 0) {
    throw new Error(`demo build failed:\n${result.stdout}\n${result.stderr}`);
  }
  return out;
}

function serveStatic(root) {
  const server = createServer((req, res) => {
    const pathname = decodeURIComponent(new URL(req.url ?? "/", "http://127.0.0.1").pathname);
    const file = normalize(join(root, pathname === "/" ? "roughs.html" : pathname));
    if (!file.startsWith(root + sep)) {
      res.writeHead(403).end();
      return;
    }
    readFile(file)
      .then((data) => {
        res.writeHead(200, {
          "Content-Type": MIME[extname(file)] ?? "application/octet-stream",
          "Cache-Control": "no-store",
          // cross-origin isolation: performance.now() at 5 us instead of the
          // 100 us coarsening (credentialless keeps the Google Fonts import)
          "Cross-Origin-Opener-Policy": "same-origin",
          "Cross-Origin-Embedder-Policy": "credentialless",
        });
        res.end(data);
      })
      .catch(() => res.writeHead(404, { "Content-Type": "text/plain" }).end("not found"));
  });
  return server;
}

async function waitTarget(cdpPort, chrome) {
  const deadline = Date.now() + 60_000;
  while (Date.now() < deadline && chrome.exitCode === null) {
    try {
      const [version, targets] = await Promise.all([
        fetch(`http://127.0.0.1:${cdpPort}/json/version`).then((r) => r.json()),
        fetch(`http://127.0.0.1:${cdpPort}/json/list`).then((r) => r.json()),
      ]);
      const page = targets.find((t) => t.type === "page");
      if (page) return { browserWs: version.webSocketDebuggerUrl, pageWs: page.webSocketDebuggerUrl, product: version.Browser };
    } catch {
      // not up yet
    }
    await sleep(150);
  }
  throw new Error("Chrome DevTools endpoint did not come up");
}

/** Resize the window so the page viewport is exactly the requested CSS size. */
async function fitViewport(browser, page, targetId) {
  const { windowId } = await browser.send("Browser.getWindowForTarget", { targetId });
  for (let attempt = 0; attempt < 3; attempt++) {
    const { result } = await page.send("Runtime.evaluate", { expression: "[innerWidth, innerHeight]", returnByValue: true });
    const [w, h] = result.value;
    if (w === params.viewport.width && h === params.viewport.height) return;
    const { bounds } = await browser.send("Browser.getWindowBounds", { windowId });
    await browser.send("Browser.setWindowBounds", {
      windowId,
      bounds: { width: bounds.width + params.viewport.width - w, height: bounds.height + params.viewport.height - h },
    });
    await sleep(300);
  }
}

async function traceDuring(browser, work) {
  const events = [];
  const done = new Promise((ok) => {
    const listener = (message) => {
      if (message.method === "Tracing.dataCollected") events.push(...message.params.value);
      if (message.method === "Tracing.tracingComplete") {
        browser.off(listener);
        ok();
      }
    };
    browser.on(listener);
  });
  await browser.send("Tracing.start", {
    transferMode: "ReportEvents",
    traceConfig: { recordMode: "recordAsMuchAsPossible", includedCategories: ["toplevel", "blink.user_timing", "__metadata"] },
  });
  let value;
  try {
    value = await work();
  } finally {
    await browser.send("Tracing.end");
    await Promise.race([done, sleep(30_000)]);
  }
  return { value, events };
}

async function runCondition({ browser, page, baseUrl, variant, dpr, run }) {
  const url = `${baseUrl}/roughs.html?v=${variant}&bench=1&dpr=${dpr}${pageQuery()}`;
  await page.send("Page.navigate", { url });
  await page.send("Page.bringToFront");
  await sleep(300);
  const ready = await callInPage(page, waitReadyInPage, { timeoutMs: 30_000 });
  if (!ready.ok) throw new Error(`${variant}/dpr${dpr}: WebGPU layer not ready (${ready.backend}: ${ready.reason})`);
  await sleep(800); // fonts / late layout settle before measuring
  const markName = `ukibori-frame-bench-${variant}-${dpr}-${run}`;
  const interactiveArgs = { mode: "interactive", frames: params.frames, warmup: params.warmup, markName, timeoutMs: 10_000 };
  let interactive;
  let mainThread = null;
  if (params.trace) {
    const traced = await traceDuring(browser, () => callInPage(page, runPhaseInPage, interactiveArgs));
    interactive = traced.value;
    mainThread = mainThreadFromTrace(traced.events, markName);
  } else {
    interactive = await callInPage(page, runPhaseInPage, interactiveArgs);
  }
  const gpuOnly = await callInPage(page, runPhaseInPage, {
    mode: "gpuOnly",
    frames: params.gpuFrames,
    warmup: 5,
    markName: `${markName}-gpu`,
    timeoutMs: 10_000,
  });
  return { variant, dpr, interactive, gpuOnly, mainThread };
}

async function captureScreenshots({ page, baseUrl }) {
  const dir = resolve(screenshotDir);
  await mkdir(dir, { recursive: true });
  const saved = [];
  for (const variant of params.variants) {
    for (const dpr of params.dprs) {
      const url = `${baseUrl}/roughs.html?v=${variant}&bench=1&dpr=${dpr}${pageQuery()}`;
      await page.send("Page.navigate", { url });
      await page.send("Page.bringToFront");
      await sleep(300);
      const ready = await callInPage(page, waitReadyInPage, { timeoutMs: 30_000 });
      if (!ready.ok) throw new Error(`${variant}/dpr${dpr}: WebGPU layer not ready (${ready.backend}: ${ready.reason})`);
      await sleep(800);
      for (const light of SCREENSHOT_LIGHTS) {
        const clip = await callInPage(page, shotLightInPage, { u: light.u, v: light.v, timeoutMs: 10_000 });
        const shot = await page.send("Page.captureScreenshot", {
          format: "png",
          clip: { ...clip, scale: 1 },
          captureBeyondViewport: false,
        });
        const file = join(dir, `${screenshotPrefix}-${variant}-dpr${dpr}-${light.name}.png`);
        await writeFile(file, Buffer.from(shot.data, "base64"));
        saved.push(file);
        process.stderr.write(`bench:frame: saved ${file}\n`);
      }
    }
  }
  return saved;
}

function summarizeCondition(rawRuns) {
  const first = rawRuns[0];
  const interactive = summarizePhase(rawRuns.map((r) => ({ raw: r.interactive, mainThread: r.mainThread })));
  const gpuOnly = summarizePhase(rawRuns.map((r) => ({ raw: r.gpuOnly, mainThread: null })));
  const warnings = rawRuns.flatMap((r) => throttleWarnings(summarizePhase([{ raw: r.interactive, mainThread: null }]), r.interactive.page));
  return { variant: first.variant, dpr: first.dpr, page: first.interactive.page, interactive, gpuOnly, warnings };
}

function compactSummary(doc) {
  const pick = (q) => (q && q.median !== null ? { median: round(q.median), p90: round(q.p90) } : null);
  return {
    schema: doc.schema,
    commit: doc.env.commit,
    dirty: doc.env.workingTreeDirty,
    conditions: doc.pooled.map((c) => ({
      variant: c.variant,
      dpr: c.dpr,
      renderSize: c.interactive.renderSize,
      rafIntervalMs: pick(c.interactive.rafInterval),
      effectiveFps: round(c.interactive.effectiveFps),
      renderCpuMs: pick(c.interactive.cpu.renderTotal),
      mainThreadBusyMs: pick(c.interactive.mainThread?.busyPerFrame),
      gpuInteractiveMs: pick(c.interactive.gpu.total),
      gpuOnlyMs: pick(c.gpuOnly.gpu.total),
      gpuOnlyStagesMs: Object.fromEntries(Object.entries(c.gpuOnly.gpu.stages).map(([k, v]) => [k, pick(v)])),
      uploadBytes: c.interactive.uploadBytes.median,
      submissions: c.interactive.submissions.median,
    })),
    warnings: doc.runs.flatMap((r) => r.conditions.flatMap((c) => c.warnings)),
  };
}
const round = (v) => (v === null || v === undefined || !Number.isFinite(v) ? null : Math.round(v * 1000) / 1000);

async function main() {
  if (!existsSync(CHROME)) throw new Error(`Chrome not found at ${CHROME} (set CHROME_PATH)`);
  const tmp = await mkdtemp(join(tmpdir(), "ukibori-frame-bench-"));
  let chrome = null;
  let server = null;
  let browser = null;
  let page = null;
  try {
    process.stderr.write("bench:frame: building demo…\n");
    const dist = await buildDemo(tmp);
    server = serveStatic(dist);
    await new Promise((r) => server.listen(0, "127.0.0.1", r));
    const baseUrl = `http://127.0.0.1:${server.address().port}`;

    const profileDir = join(tmp, "chrome-profile");
    await mkdir(profileDir, { recursive: true });
    const cdpPort = await freePort();
    chrome = spawn(CHROME, [...CHROME_FLAGS, `--remote-debugging-port=${cdpPort}`, `--user-data-dir=${profileDir}`, "about:blank"], {
      stdio: ["ignore", "ignore", "pipe"],
    });
    chrome.stderr.on("data", () => {});
    const endpoints = await waitTarget(cdpPort, chrome);
    browser = connectCdp(endpoints.browserWs);
    page = connectCdp(endpoints.pageWs);
    await Promise.all([browser.ready, page.ready]);
    await page.send("Runtime.enable");
    await page.send("Page.enable");
    const { targetInfos } = await browser.send("Target.getTargets");
    const pageTarget = targetInfos.find((t) => t.type === "page");
    if (!params.headless) await fitViewport(browser, page, pageTarget.targetId);

    if (stressMode) {
      const rows = [];
      for (const variant of params.variants) {
        for (const dpr of params.dprs) {
          await page.send("Page.navigate", { url: `${baseUrl}/roughs.html?v=${variant}&bench=1&dpr=${dpr}${pageQuery()}` });
          await sleep(300);
          const ready = await callInPage(page, waitReadyInPage, { timeoutMs: 30_000 });
          if (!ready.ok) throw new Error(`${variant}/dpr${dpr}: WebGPU layer not ready (${ready.backend}: ${ready.reason})`);
          await sleep(800);
          for (const light of SCREENSHOT_LIGHTS) {
            const r = await callInPage(page, stressInPage, { u: light.u, v: light.v, frames: params.frames, timeoutMs: 30_000 });
            rows.push({ variant, dpr, light: light.name, ...r.medians });
            console.log(`${variant} dpr${dpr} ${light.name}: ${JSON.stringify(r.medians)}${process.env.STRESS_DEBUG ? " " + JSON.stringify(r.sample) : ""}`);
          }
        }
      }
      console.log(`${MARKER} ${JSON.stringify({ stress: rows })}`);
      return;
    }
    if (screenshotDir !== null) {
      const saved = await captureScreenshots({ page, baseUrl });
      console.log(`${MARKER} ${JSON.stringify({ screenshots: saved })}`);
      return;
    }

    // environment (adapter info needs a secure-context page with WebGPU)
    await page.send("Page.navigate", { url: `${baseUrl}/roughs.html` });
    await sleep(500);
    const pageEnv = await callInPage(page, describeEnvironmentInPage);
    const env = {
      timestamp: new Date().toISOString(),
      commit: gitCommitSync(repoRoot),
      workingTreeDirty: isWorkingTreeDirty({ porcelain: gitStatusPorcelain(repoRoot) }),
      cpuModel: cpus()[0]?.model ?? "unknown",
      browser: endpoints.product,
      userAgent: pageEnv.userAgent,
      adapter: pageEnv.adapter ? `${pageEnv.adapter.vendor} ${pageEnv.adapter.architecture} ${pageEnv.adapter.description}`.trim() : null,
      timestampQuery: pageEnv.adapter?.timestampQuery ?? false,
      mode: params.headless ? "headless" : "headed (foreground window)",
    };

    const rawByCondition = new Map();
    const runs = [];
    for (let run = 1; run <= params.runs; run++) {
      const conditions = [];
      for (const variant of params.variants) {
        for (const dpr of params.dprs) {
          process.stderr.write(`bench:frame: run ${run}/${params.runs} ${variant.toUpperCase()} dpr ${dpr}…\n`);
          const raw = await runCondition({ browser, page, baseUrl, variant, dpr, run });
          const key = `${variant}/${dpr}`;
          if (!rawByCondition.has(key)) rawByCondition.set(key, []);
          rawByCondition.get(key).push(raw);
          conditions.push(summarizeCondition([raw]));
        }
      }
      runs.push({ run, conditions });
    }
    const pooled = [...rawByCondition.values()].map(summarizeCondition);
    const doc = { schema: FRAME_BENCH_SCHEMA, env, params, pooled, runs };
    const markdown = formatMarkdown(doc);

    await mkdir(outDir, { recursive: true });
    const stamp = env.timestamp.replace(/[:.]/g, "-");
    const json = JSON.stringify(doc, null, 2);
    await writeFile(join(outDir, `frame-${stamp}.json`), json);
    await writeFile(join(outDir, `frame-${stamp}.md`), markdown + "\n");
    await writeFile(join(outDir, "frame-latest.json"), json);
    await writeFile(join(outDir, "frame-latest.md"), markdown + "\n");

    console.log(markdown);
    console.log("");
    console.log(`results: ${join(outDir, `frame-${stamp}.json`)}`);
    console.log(`${MARKER} ${JSON.stringify(compactSummary(doc))}`);
    if (keepOpen) {
      process.stderr.write("bench:frame: --keep-open: press Ctrl+C to close Chrome\n");
      await new Promise(() => {});
    }
  } finally {
    page?.close();
    browser?.close();
    if (chrome !== null && chrome.exitCode === null) {
      const exited = new Promise((r) => chrome.once("exit", r));
      chrome.kill("SIGKILL");
      await Promise.race([exited, sleep(10_000)]);
    }
    if (server !== null) {
      server.closeAllConnections?.();
      await new Promise((r) => server.close(r));
    }
    await rm(tmp, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
  }
}

main().catch((error) => {
  console.log(`${MARKER_FAIL} ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
});
