// Run against the isolated station from scripts/study_spatial_project.py.
import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
const [base, output] = process.argv.slice(2);
if (!base || !output || new URL(base).hostname !== "127.0.0.1")
  throw new Error(
    "Pass the loopback fixture station and a new evidence directory.",
  );
await fs.mkdir(output, { recursive: false });
const browser = await chromium.launch();
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 1,
  });
  const errors = [];
  page.on("pageerror", (err) => errors.push(err.message));
  await page.goto(base);
  await page.getByRole("tab", { name: "Projects", exact: true }).click();
  await page.getByRole("button", { name: /Stereo marker acceptance/ }).click();
  await page
    .getByRole("button", { name: "Start monitoring", exact: true })
    .click();
  await page
    .getByRole("tab", { name: "Monitor", selected: true, exact: true })
    .waitFor();
  await page.getByRole("tab", { name: "Spatial Monitor", exact: true }).click();
  const row = page.getByRole("row", { name: /Amber marker/ });
  await row.waitFor({ timeout: 18000 });
  const get = async (route) => (await page.request.get(base + route)).json();
  const deadline = Date.now() + 10000;
  let state = await get("/api/spatial/state");
  while (
    (state.scene?.objects?.[0]?.trail?.length ?? 0) < 20 &&
    Date.now() < deadline
  ) {
    await new Promise((resolve) => setTimeout(resolve, 150));
    state = await get("/api/spatial/state");
  }
  assert.ok(
    state.scene?.objects?.[0]?.trail?.length >= 20,
    "Expected at least 20 measured trail points",
  );
  assert.equal(state.scene.counts.join(","), "1,1");
  const before = await page.locator("canvas").evaluate((c) => c.toDataURL());
  await page.getByLabel("Viewpoint").selectOption("Top-down");
  await page.getByRole("button", { name: "Zoom in" }).click();
  const after = await page.locator("canvas").evaluate((c) => c.toDataURL());
  assert.notEqual(before, after);
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await page.getByText("Scene layers", { exact: true }).click();
  await page.getByLabel("Depth uncertainty", { exact: true }).check();
  await page.getByText("Scene layers", { exact: true }).click();
  await page.screenshot({ path: path.join(output, "spatial-monitor.png") });
  await page
    .getByLabel("Layout", { exact: true })
    .selectOption("Cameras and scene");
  await page.waitForFunction(() =>
    Array.from(document.querySelectorAll(".sp-feeds img")).every(
      (i) => i.naturalWidth > 0,
    ),
  );
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    fullPage: true,
    path: path.join(output, "stereo-feeds-and-scene.png"),
  });
  await page.getByLabel("Layout", { exact: true }).selectOption("Scene");
  await page
    .getByText("Point clouds and spatial exports", { exact: true })
    .click();
  await page
    .getByLabel("Reconstruction", { exact: true })
    .selectOption("dense");
  await page.getByRole("button", { name: "Capture point cloud" }).click();
  const link = page.getByRole("link", { name: "Export PLY" });
  await link.waitFor({ timeout: 12000 });
  const ply = await page.request.get(
    new URL(await link.getAttribute("href"), base).href,
  );
  assert.equal(ply.status(), 200);
  const text = await ply.text();
  assert.match(text, /element vertex [1-9][0-9]*/);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page
    .locator(".sp-scene")
    .screenshot({ path: path.join(output, "dense-scene.png") });
  await page.getByRole("button", { name: "Return to live scene" }).click();
  const stop = await page.request.post(
    base + "/api/projects/runs/" + state.run_id + "/stop",
  );
  assert.equal(stop.status(), 200);
  const run = await stop.json();
  assert.equal(run.sync.pending, 0);
  assert.ok(run.outputs.some((f) => f.kind === "spatial"));
  assert.equal((await page.request.get(ply.url())).status(), 200);
  assert.equal(errors.length, 0, JSON.stringify(errors));
  const report = {
    scope:
      "Local CPU ONNX inference on generated paired AVI footage through the project workflow",
    camera_model: "Color marker engineering fixture",
    run_id: state.run_id,
    profile_id: state.profile.id,
    counts: state.scene.counts,
    sync_error_ms: state.scene.sync_error_ms,
    objects: state.scene.objects,
    excel: run.sync.workbooks.map((f) => path.basename(f)),
    detected_cloud_vertices: Number(/element vertex (\d+)/.exec(text)[1]),
    outputs: run.outputs.map((f) => ({
      kind: f.kind,
      filename: path.basename(f.path),
    })),
    page_errors: errors,
    checks: [
      "Started a saved project",
      "Read measured identities and coordinates",
      "Changed viewpoint and zoom",
      "Reset view",
      "Toggled uncertainty",
      "Loaded both source feeds",
      "Reconstructed and exported dense PLY",
      "Finalized spatial recording and synchronized workbook",
    ],
  };
  await fs.writeFile(
    path.join(output, "browser-results.json"),
    JSON.stringify(report, null, 2),
  );
  console.log(
    JSON.stringify({
      run: state.run_id,
      counts: report.counts,
      cloud: report.detected_cloud_vertices,
      outputs: report.outputs,
    }),
  );
} finally {
  await browser.close();
}
