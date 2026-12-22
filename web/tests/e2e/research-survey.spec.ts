import { test, expect } from "@playwright/test";
import { readFile } from "node:fs/promises";
import path from "node:path";

test("estimate a fixed surveyed habitat point on recorded footage", async ({
  page,
  request,
}, info) => {
  const video = await readFile(path.resolve(".e2e-fixtures/reef.avi"));
  const stored = await request.post("/api/sources/video", {
    multipart: {
      video: {
        name: "fixed-plot.avi",
        mimeType: "video/x-msvideo",
        buffer: video,
      },
    },
  });
  expect(stored.ok()).toBeTruthy();
  const { id } = await stored.json();
  await page.goto("/");
  await page.getByRole("tab", { name: "Settings", exact: true }).click();
  await page.getByText("Import timed video telemetry", { exact: true }).click();
  await page.getByLabel("Recorded source").selectOption(id);
  await page.getByLabel("Telemetry format").selectOption("csv");
  await page
    .getByLabel("CSV platform track file")
    .setInputFiles({
      name: "station.csv",
      mimeType: "text/csv",
      buffer: Buffer.from(
        "start_ms,end_ms,latitude,longitude\n0,100,20,-155\n100,200,20.00001,-155.00001",
      ),
    });
  await expect(
    page.getByRole("figure", { name: "Recorded platform positions" }),
  ).toContainText("2 platform fixes");
  await page.getByText("Recorded map layers and geographic filter").click();
  await page.getByLabel("Geographic bounds").fill("5,10,6,11");
  await page.getByRole("button", { name: "Apply map filter" }).click();
  await expect(
    page.getByText("No geographic fixes in these cues."),
  ).toBeVisible();
  await page.getByRole("button", { name: "Clear map filter" }).click();
  await page
    .getByText("Georeference a fixed habitat plot", { exact: true })
    .click();
  const img = page.getByRole("img", { name: /Survey frame/ });
  await expect(img).toBeVisible();
  const coords = [
    [0.1, 0.1],
    [0.9, 0.1],
    [0.9, 0.9],
    [0.1, 0.9],
    [0.3, 0.4],
    [0.7, 0.6],
  ];
  for (const [i, [x, y]] of coords.entries()) {
    const values = {
      x,
      y,
      latitude: 20 + 0.0001 * y,
      longitude: -155 + 0.0001 * x,
    };
    for (const [k, v] of Object.entries(values))
      await page
        .getByLabel(k + " · mark " + (i + 1), { exact: true })
        .fill(String(v));
  }
  await page
    .getByRole("button", { name: "Mark habitat point on frame" })
    .click();
  await img.click();
  await page
    .getByLabel("Survey reference", { exact: true })
    .fill("Generated fixed plot");
  await page.getByLabel("Survey position error (m)").fill(".08");
  await page.getByLabel("Marking error (source pixels)").fill("1");
  await page.getByLabel("Maximum acceptable check error (m)").fill(".3");
  await page.getByLabel(/share|lie on the same stationary plane/).check();
  await page
    .getByRole("button", { name: "Estimate surveyed position" })
    .click();
  await expect(
    page.getByText(/Estimated habitat longitude, latitude/),
  ).toContainText("Independent check errors");
  const download = page.waitForEvent("download");
  await page
    .getByRole("button", { name: "Download surveyed point and provenance" })
    .click();
  const saved = await download;
  const data = JSON.parse(await readFile((await saved.path())!, "utf8"));
  expect(data.properties.source_id).toBe(id);
  expect(data.properties.frame_bgr_sha256).toMatch(/^[0-9a-f]{64}$/);
  expect(data.geometry.coordinates[0]).toBeCloseTo(-154.99995, 5);
  await page.screenshot({ path: info.outputPath("survey-result.png") });
  await page.getByLabel("latitude · mark 5", { exact: true }).fill("20.001");
  await page
    .getByRole("button", { name: "Estimate surveyed position" })
    .click();
  await expect(page.getByText(/exceeds the declared tolerance/)).toBeVisible();
});
