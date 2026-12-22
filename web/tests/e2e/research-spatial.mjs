// Run against a fresh loopback station prepared by scripts/study_spatial_project.py.
import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";

const [base, out] = process.argv.slice(2);
if (new URL(base).hostname !== "127.0.0.1")
  throw Error("Use a local controlled station.");
await fs.mkdir(out);
const browser = await chromium.launch();
let run;
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
try {
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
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
  const state = async () =>
    (await page.request.get(base + "/api/spatial/state")).json();
  const initial = await state();
  run = initial.run_id;
  const profile = await (
    await page.request.get(base + "/api/spatial/profiles/" + initial.profile.id)
  ).json();
  const wait = page.waitForResponse((response) =>
    response.url().endsWith("/profiles/import"),
  );
  await page.getByLabel("Import Edge calibration JSON").setInputFiles({
    name: "checked-profile.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(profile)),
  });
  const imported = await wait;
  assert.equal(imported.status(), 200);
  const importedProfile = await imported.json();
  assert.equal(importedProfile.id, initial.profile.id);
  await page
    .getByText("Point clouds and spatial exports", { exact: true })
    .click();
  await page.getByLabel("Reconstruction").selectOption("dense");
  await page.getByLabel("Minimum range (m)", { exact: true }).fill("0.6");
  await page.getByLabel("Maximum range (m)", { exact: true }).fill("3");
  const waitCloud = page.waitForResponse((r) =>
    r.url().endsWith("/api/spatial/cloud"),
  );
  await page.getByRole("button", { name: "Capture point cloud" }).click();
  const cloudResponse = await waitCloud;
  assert.equal(cloudResponse.status(), 200);
  const cloud = await cloudResponse.json();
  assert.ok(cloud.retained_points > 0);
  const maps = {};
  for (const key of ["depth", "disparity", "relative_depth_sigma"]) {
    await page.getByLabel("Captured rectified map").selectOption(key);
    const img = page.getByAltText(key + " at valid stereo correspondences");
    await img.evaluate((el) => el.decode());
    const dims = await img.evaluate((el) => [
      el.naturalWidth,
      el.naturalHeight,
    ]);
    assert.deepEqual(dims, [640, 480]);
    const { unit, minimum, maximum } = cloud.diagnostic_maps[key];
    maps[key] = { dims, unit, minimum, maximum };
  }
  await page.screenshot({ path: path.join(out, "maps.png"), fullPage: true });
  const csvLink = await page
    .getByRole("link", { name: "Export metric trajectories CSV" })
    .getAttribute("href");
  const csv = await (await page.request.get(base + csvLink)).text();
  const [header, ...rows] = csv.trim().split(/\r?\n/);
  assert.match(header, /profile_sha256/);
  assert.match(header, /z_m/);
  assert.ok(rows.length >= 2);
  await fs.writeFile(path.join(out, "trajectories.csv"), csv);
  const current = await state();
  assert.equal(current.scene.profile_sha256, importedProfile.profile_sha256);
  assert.ok(current.synchronization.paired > 0);
  assert.deepEqual(errors, []);
  await fs.writeFile(
    path.join(out, "receipt.json"),
    JSON.stringify(
      {
        run,
        importedProfile,
        cloud_points: cloud.retained_points,
        maps,
        valid: cloud.diagnostic_maps.valid_pixels,
        total: cloud.diagnostic_maps.total_pixels,
        synchronization: current.synchronization,
        csv_rows: rows.length,
        clock: current.scene.synchronization_basis,
        scene_units: current.scene.units,
        errors,
      },
      null,
      2,
    ),
  );
} finally {
  if (run)
    await page.request.post(base + "/api/projects/runs/" + run + "/stop");
  await browser.close();
}
