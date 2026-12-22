import path from "node:path";
import { expect, test } from "@playwright/test";

test("research workspaces preserve appearance and fit field displays", async ({
  page,
}, info) => {
  await page.goto("/");
  const health = await (await page.request.get("/api/health")).json();
  await expect(page.locator("footer")).toContainText("ReefVision Edge v" + health.version + " Field Optimization Edition");
  for (const [width, height] of [
    [1366, 768],
    [1920, 1080],
  ]) {
    await page.setViewportSize({ width, height });
    for (const theme of ["light", "dark"]) {
      await page.getByRole("tab", { name: "Settings", exact: true }).click();
      await page.getByLabel("Workspace appearance").selectOption(theme);
      await page.reload();
      await expect(page.locator("html")).toHaveAttribute(
        "data-appearance",
        theme,
      );
      for (const name of [
        "Projects",
        "Monitor",
        "Spatial Monitor",
        "Models",
        "Events",
        "Recordings and Data",
        "Settings",
      ]) {
        await page.getByRole("tab", { name, exact: true }).click();
        await expect(
          page.getByRole("tab", { name, exact: true }),
        ).toHaveAttribute("aria-selected", "true");
        expect(
          await page.evaluate(
            () => document.documentElement.scrollWidth <= window.innerWidth + 1,
          ),
        ).toBe(true);
        if (name === "Monitor" || name === "Spatial Monitor") {
          await page.screenshot({
            path: path.join(
              info.outputDir,
              theme + "-" + width + "-" + name.replaceAll(" ", "-") + ".png",
            ),
          });
        }
      }
    }
  }
});
