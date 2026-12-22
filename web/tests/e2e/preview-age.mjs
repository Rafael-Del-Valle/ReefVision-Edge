// Read the instrumented replay at each animation callback after the normal canvas draw.
import { chromium } from "@playwright/test";
import { writeFile } from "node:fs/promises";

const [origin, output] = process.argv.slice(2);
if (new URL(origin).hostname !== "127.0.0.1") throw Error("Expected a loopback replay");
const browser = await chromium.launch();
try {
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  await page.goto(origin);
  await page.getByRole("tab", { name: "Monitor", exact: true }).click();
  const canvas = page.locator('canvas[data-endpoint*="/api/projects/runs/"]').first();
  await canvas.waitFor();
  await page.waitForFunction(() => document.querySelector('canvas[data-endpoint*="/api/projects/runs/"]')?.width === 320);
  const sample = await canvas.evaluate((surface) => new Promise(resolve => {
    const image = surface.getContext("2d");
    const frames = [];
    const start = performance.now();
    let previous = -1;
    function tick() {
      const utc = performance.timeOrigin + performance.now();
      const row = image.getImageData(0, 144, 160, 12).data;
      let index = 0, valid = true;
      for (let bit = 0; bit < 9; bit++) {
        const x = 10 + bit * 16;
        const upper = row[x * 4], lower = row[(8 * 160 + x) * 4];
        if (Math.abs(upper - lower) < 135) valid = false;
        if (upper > 128) index += 2 ** bit;
      }
      if (valid && index !== previous) {
        frames.push({ index, utc_ms: utc });
        previous = index;
      }
      if (performance.now() - start >= 12000) resolve({ elapsed_ms: performance.now() - start, frames });
      else requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }));
  if (sample.frames.length < 20) throw Error("Too few identifiable displayed frames");
  await writeFile(output, JSON.stringify({ browser: browser.version(), ...sample }, null, 2));
} finally {
  await browser.close();
}
