// Measure the shipped canvas against a private running stereo fixture, then stop that station.
import { chromium } from "@playwright/test";
import { spawn } from "node:child_process";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import net from "node:net";
import path from "node:path";
import { once } from "node:events";
const output = path.resolve(process.argv[2] || "");
const root = process.cwd();
if (!output.startsWith(path.join(root, ".artifacts") + path.sep))
  throw Error("Choose a fresh Edge artifact directory");
await fs.mkdir(output, { recursive: false });
const portServer = net.createServer();
portServer.listen(0, "127.0.0.1");
await once(portServer, "listening");
const port = portServer.address().port;
await new Promise((resolve) => portServer.close(resolve));
const base = "http://127.0.0.1:" + port;
const py =
  process.platform === "win32"
    ? ".venv/Scripts/python.exe"
    : ".venv/bin/python";
const backend = spawn(
  py,
  [
    "-B",
    "scripts/study_spatial_project.py",
    path.join(output, "station"),
    "--port",
    String(port),
  ],
  {
    cwd: root,
    windowsHide: true,
    env: { ...process.env, PYTHONPATH: path.join(root, "src") },
    stdio: ["ignore", "pipe", "pipe"],
  },
);
let log = "";
backend.stderr.on("data", (v) => {
  log = (log + v).slice(-10000);
});
backend.stdout.on("data", (v) => {
  log = (log + v).slice(-10000);
});
let browser, rid;
try {
  const deadline = Date.now() + 90000;
  let ready = false;
  while (Date.now() < deadline && !ready && backend.exitCode === null) {
    try {
      ready = (await fetch(base + "/api/health")).ok;
    } catch {}
    if (!ready) await new Promise((resolve) => setTimeout(resolve, 300));
  }
  assert.ok(ready, log);
  const get = async (url) => await (await fetch(base + url)).json();
  const [p] = await get("/api/projects");
  const cfg = await get("/api/projects/" + p.id);
  for (const key of ["id", "archived", "updated"]) delete cfg[key];
  for (const cam of cfg.cameras) cam.loop = true;
  const res = await fetch(base + "/api/projects/" + p.id, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(cfg),
  });
  assert.ok(res.ok, await res.text());
  browser = await chromium.launch();
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 1,
  });
  await page.addInitScript(() => {
    const originalGet = HTMLCanvasElement.prototype.getContext;
    const originalText = CanvasRenderingContext2D.prototype.fillText;
    const starts = new WeakMap();
    window.spatialDrawTimes = [];
    HTMLCanvasElement.prototype.getContext = function (...args) {
      if (args[0] === "2d" && this.closest(".sp-canvas-wrap"))
        starts.set(this, performance.now());
      return originalGet.apply(this, args);
    };
    CanvasRenderingContext2D.prototype.fillText = function (...args) {
      const result = originalText.apply(this, args);
      if (String(args[0]).startsWith("Grid ") && starts.has(this.canvas)) {
        window.spatialDrawTimes.push(
          performance.now() - starts.get(this.canvas),
        );
        starts.delete(this.canvas);
      }
      return result;
    };
  });
  await page.goto(base);
  await page.getByRole("tab", { name: "Projects", exact: true }).click();
  await page.getByRole("button", { name: /Stereo marker acceptance/ }).click();
  await page
    .getByRole("button", { name: "Start monitoring", exact: true })
    .click();
  await page
    .getByRole("tab", { name: "Monitor", exact: true, selected: true })
    .waitFor();
  [rid] = (await get("/api/projects/runs/active")).map((r) => r.id);
  await page.getByRole("tab", { name: "Spatial Monitor", exact: true }).click();
  await page.getByRole("row", { name: /Amber marker/ }).waitFor();
  async function views() {
    const values = [];
    const names = ["Top-down", "Side", "Front", "Perspective"];
    for (let index = 0; index < 100; index++) {
      const before = await page.evaluate(() => window.spatialDrawTimes.length);
      await page.getByLabel("Viewpoint").selectOption(names[index % 4]);
      await page.waitForFunction(
        (n) => window.spatialDrawTimes.length > n,
        before,
      );
      const value = await page.evaluate(() => window.spatialDrawTimes.at(-1));
      if (index >= 10) values.push(value);
    }
    values.sort((a, b) => a - b);
    return {
      draws: values.length,
      median_ms: values[Math.floor(values.length * 0.5)],
      p95_ms: values[Math.floor(values.length * 0.95)],
    };
  }
  const sparseScene = await views();
  await page
    .getByText("Point clouds and spatial exports", { exact: true })
    .click();
  await page
    .getByLabel("Reconstruction", { exact: true })
    .selectOption("dense");
  const capture = page.waitForResponse(
    (r) =>
      r.url().includes("/api/spatial/cloud") && r.request().method() === "POST",
  );
  const t = performance.now();
  await page.getByRole("button", { name: "Capture point cloud" }).click();
  const cloud = await (await capture).json();
  await page.getByRole("link", { name: "Export PLY" }).waitFor();
  const ms = performance.now() - t;
  assert.ok(cloud.retained_points > 1000);
  const denseScene = await views();
  const state = await get("/api/spatial/state");
  const result = {
    browser: browser.version(),
    scene_capture_pair: cloud.pair_id,
    scene_capture_xyz_m: cloud.scene.objects.map((o) => o.xyz_m),
    last_live_pair: state.scene.pair_id,
    canvas: await page.locator("canvas").evaluate((c) => [c.width, c.height]),
    viewport: [1440, 1000],
    dpr: 1,
    objects_and_trails: sparseScene,
    dense_points: denseScene,
    dense_retained_points: cloud.retained_points,
    dense_capture_to_export_link_ms: ms,
  };
  await fs.writeFile(
    path.join(output, "browser.json"),
    JSON.stringify(result, null, 2) + "\n",
  );
  console.log(JSON.stringify(result));
} finally {
  if (rid)
    await fetch(base + "/api/projects/runs/" + rid + "/stop", {
      method: "POST",
    }).catch(() => {});
  await browser?.close();
  const stopped =
    backend.exitCode === null ? once(backend, "exit") : Promise.resolve();
  if (backend.exitCode === null) backend.kill();
  await stopped;
  await fs.writeFile(path.join(output, "service-tail.log"), log);
}
