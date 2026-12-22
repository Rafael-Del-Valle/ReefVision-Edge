import { test, expect } from "@playwright/test";
import { readFile, mkdir } from "node:fs/promises";
import path from "node:path";

test("recorded footage can display and export its own timed platform track", async ({
  page,
  request,
}) => {
  const footage = await readFile(path.resolve(".e2e-fixtures/reef.avi"));
  const registration = await request.post("/api/sources/video", {
    multipart: {
      video: {
        name: "track-fixture.avi",
        mimeType: "video/x-msvideo",
        buffer: footage,
      },
    },
  });
  expect(registration.ok()).toBeTruthy();
  const { id } = await registration.json();
  await page.goto("/");
  await page.getByRole("tab", { name: "Settings", exact: true }).click();
  await page.getByText("Import timed video telemetry", { exact: true }).click();
  await page.getByLabel("Recorded source").selectOption(id);
  await page.getByLabel("Video time offset (ms)").fill("120");
  await page.getByLabel("DJI-compatible SRT file").setInputFiles({
    name: "platform.srt",
    mimeType: "text/plain",
    buffer: Buffer.from(
      "1\n00:00:00,000 --> 00:00:00,400\n[latitude: 18.01] [longitude: -63.21]\n\n2\n00:00:00,400 --> 00:00:00,800\n[latitude: 18.011] [longitude: -63.209]\n",
    ),
  });
  await expect(page.getByText(/2 platform fixes/)).toBeVisible();
  const download = page.getByRole("link", {
    name: "Download full GeoJSON track",
  });
  const track = await (
    await request.get((await download.getAttribute("href"))!)
  ).json();
  expect(track.features[0].properties.start_ms).toBe(120);
  expect(track.features[1].geometry.coordinates).toEqual([-63.209, 18.011]);
  const out = process.env.REEFVISION_EDGE_QA_SCREENSHOTS;
  if (out) {
    await mkdir(out, { recursive: true });
    for (const [width, height] of [
      [1366, 768],
      [1920, 1080],
    ]) {
      await page.setViewportSize({ width, height });
      await download.scrollIntoViewIfNeeded();
      await page.screenshot({
        path: path.join(out, `recorded-track-${width}.png`),
      });
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width + 1);
    }
  }
});
