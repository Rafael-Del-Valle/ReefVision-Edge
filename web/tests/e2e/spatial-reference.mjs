// Exercise the operator workflow against scripts/study_spatial_project.py on loopback.
import { chromium } from "@playwright/test";
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
const [base, out] = process.argv.slice(2);
if (new URL(base).hostname !== "127.0.0.1")
  throw Error("Use a local controlled fixture.");
await fs.mkdir(out);
const browser = await chromium.launch();
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
  });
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
  await page
    .getByText("Check a known reference length", { exact: true })
    .click();
  await page.getByLabel("Known length (m)", { exact: true }).fill("0.1");
  await page.getByLabel("Allowed error (m)", { exact: true }).fill("0.003");
  await page
    .getByRole("combobox", { name: /^Reference origin/ })
    .selectOption("controlled");
  await page
    .getByRole("combobox", { name: /^Reference medium/ })
    .selectOption("in_situ_water");
  // Pinhole projection of a horizontal 100 mm bar at 2 m using the fixture renderer, independent of the solved calibration.
  for (const [side, points] of [
    [
      "Left",
      [
        [320, 240],
        [351, 240],
      ],
    ],
    [
      "Right",
      [
        [282.8, 240],
        [313.8, 240],
      ],
    ],
  ]) {
    for (const [j, mark] of ["A", "B"].entries()) {
      for (const [i, axis] of ["x", "y"].entries()) {
        await page
          .getByLabel(side + " endpoint " + mark + " " + axis + " (px)", {
            exact: true,
          })
          .fill(String(points[j][i]));
      }
    }
  }
  await page
    .getByLabel("Reference or frame description")
    .fill("Ideal fixture 100 mm bar at 2 m, two corresponding endpoints");
  const save = page.getByRole("button", {
    name: "Save reference check",
    exact: true,
  });
  await save.click();
  await page
    .getByText("Use a reference from the calibration medium.", { exact: true })
    .waitFor();
  await page
    .getByRole("combobox", { name: /^Reference medium/ })
    .selectOption("air");
  await save.click();
  await page
    .getByText("Saved within the specified tolerance.", { exact: true })
    .waitFor();
  await page.getByLabel("Known length (m)", { exact: true }).fill("0.2");
  await page
    .getByLabel("Reference or frame description")
    .fill("Deliberately wrong 200 mm control");
  await save.click();
  await page
    .getByText("Saved outside the specified tolerance.", { exact: true })
    .waitFor();
  const state = await (
    await page.request.get(base + "/api/spatial/state")
  ).json();
  const profile = await (
    await page.request.get(base + "/api/spatial/profiles/" + state.profile.id)
  ).json();
  const checks = profile.reference_checks;
  assert.equal(checks.length, 2);
  assert.equal(checks[0].within_tolerance, true);
  assert.equal(checks[1].within_tolerance, false);
  assert.equal(checks[0].evidence, "controlled");
  assert.equal(checks[0].profile_sha256.length, 64);
  assert.deepEqual(errors, []);
  const receipt = {
    checks,
    scene_profile_sha256: state.scene?.profile_sha256,
    scene_units: state.scene?.units,
    scene_frame: state.scene?.frame,
    errors,
  };
  assert.equal(receipt.scene_profile_sha256, checks[0].profile_sha256);
  await page.screenshot({
    path: path.join(out, "reference-check.png"),
    fullPage: true,
  });
  await fs.writeFile(
    path.join(out, "receipt.json"),
    JSON.stringify(receipt, null, 2),
  );
  assert.equal(
    (
      await page.request.post(
        base + "/api/projects/runs/" + state.run_id + "/stop",
      )
    ).status(),
    200,
  );
} finally {
  await browser.close();
}
