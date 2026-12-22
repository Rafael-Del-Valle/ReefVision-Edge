// Exercise a dedicated local browser renderer while the backend owns an active recording.
import { chromium } from "playwright";
import { writeFile } from "node:fs/promises";
import { join } from "node:path";
const [origin, rid, out] = process.argv.slice(2);
if (new URL(origin).hostname !== "127.0.0.1")
  throw Error("Expected a private loopback fixture");
const browser = await chromium.launch({ channel: "msedge", headless: true });
const ctx = await browser.newContext({
  viewport: { width: 1366, height: 768 },
});
const status = async () => {
  const response = await ctx.request.get(origin + "/api/projects/runs/" + rid);
  if (!response.ok()) throw Error("Run unavailable");
  return (await response.json()).cameras.a;
};
async function monitor() {
  const page = await ctx.newPage();
  await page.goto(origin);
  await page.getByRole("tab", { name: "Monitor", exact: true }).click();
  await page.waitForFunction(() =>
    [...document.querySelectorAll("canvas")].some(
      (c) =>
        c.dataset.endpoint?.includes("/api/projects/runs/") &&
        c.width === 160 &&
        c.height === 90,
    ),
  );
  return page;
}
try {
  const page = await monitor(),
    layouts = [];
  for (const [width, height] of [
    [1366, 768],
    [1920, 1080],
  ]) {
    await page.setViewportSize({ width, height });
    const canvas = page.locator("canvas").first();
    await canvas.scrollIntoViewIfNeeded();
    const size = await canvas.evaluate((c) => ({
      pixels: [c.width, c.height],
      surface: [c.clientWidth, c.clientHeight],
      objectFit: getComputedStyle(c).objectFit,
      pageWidth: document.documentElement.scrollWidth,
    }));
    if (
      size.pageWidth > width ||
      (size.objectFit !== "contain" &&
        Math.abs(
          size.pixels[0] / size.pixels[1] - size.surface[0] / size.surface[1],
        ) > 0.04)
    )
      throw Error(
        "Distorted or overflowing camera view: " + JSON.stringify(size),
      );
    await page.screenshot({ path: join(out, "monitor-" + width + ".png") });
    layouts.push({ width, height, ...size });
  }
  const before = await status(),
    cdp = await ctx.newCDPSession(page);
  const crashed = page.waitForEvent("crash", { timeout: 12000 });
  void cdp.send("Page.crash").catch(() => {});
  await crashed;
  const t = performance.now();
  await new Promise((ok) => setTimeout(ok, 2400));
  const during = await status();
  await page.close().catch(() => {});
  const recovered = await monitor();
  const after = await status();
  if (!(
    during.capture_frames > before.capture_frames &&
    during.inference_frames > before.inference_frames &&
    after.capture_frames >= during.capture_frames
  ))
    throw Error("Capture/inference continuity failed");
  await recovered.close();
  await writeFile(
    join(out, "renderer.json"),
    JSON.stringify(
      {
        chromium: browser.version(),
        layouts,
        actual_renderer_crash: true,
        continuing_backend_run: rid,
        restore_seconds: (performance.now() - t) / 1000,
        frames: [
          before.capture_frames,
          during.capture_frames,
          after.capture_frames,
        ],
        inferences: [
          before.inference_frames,
          during.inference_frames,
          after.inference_frames,
        ],
        drops: [
          before.dropped_frames,
          during.dropped_frames,
          after.dropped_frames,
        ],
        recovery: "New browser renderer attached by the qualification driver",
      },
      null,
      2,
    ),
  );
} finally {
  await browser.close();
}
