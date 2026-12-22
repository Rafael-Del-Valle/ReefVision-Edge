import path from "node:path";
import { mkdir, mkdtemp } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const root = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../..",
);
test("a researcher creates, resumes and reviews a named project", async ({
  page,
  request,
}) => {
  const output = await mkdtemp(
    path.join(root, ".artifacts", "project-browser-"),
  );
  const video = path.join(output, "video"),
    excel = path.join(output, "excel");
  await Promise.all([mkdir(video), mkdir(excel)]);
  await page.goto("/");
  await page.getByRole("tab", { name: "Projects", exact: true }).click();
  await page.getByLabel("Project name", { exact: true }).fill("Shelf survey");
  await page.getByRole("button", { name: "Import model", exact: true }).click();
  await page
    .getByLabel("ONNX model", { exact: true })
    .setInputFiles(path.join(root, "web/.e2e-fixtures/tiny.onnx"));
  await page
    .getByLabel("Model metadata", { exact: true })
    .setInputFiles(path.join(root, "web/.e2e-fixtures/metadata.json"));
  await page.getByLabel("Edit a local metadata copy").check();
  const editor = page.getByLabel("Model metadata JSON");
  await expect(editor).toHaveValue(/Tiny Coral Detector/);
  const metadata = JSON.parse(await editor.inputValue());
  metadata.name = "Tiny Coral Detector reviewed";
  await editor.fill(JSON.stringify(metadata));
  await page
    .getByRole("button", { name: "Register ONNX", exact: true })
    .click();
  await expect(
    page.getByText(/Tiny Coral Detector reviewed/).first(),
  ).toBeVisible();
  await page.getByRole("tab", { name: "Projects", exact: true }).click();
  await expect(page.getByLabel("Project name", { exact: true })).toHaveValue(
    "Shelf survey",
  );
  await page
    .getByText("Register a camera or import footage", { exact: true })
    .click();
  await page
    .getByLabel("Recorded video", { exact: true })
    .setInputFiles(path.join(root, "web/.e2e-fixtures/reef.avi"));
  const source = page.getByRole("combobox", { name: "Source", exact: true });
  await expect(source).toContainText("reef.avi");
  await source.selectOption({ index: 1 });
  await page
    .getByRole("combobox", { name: "Model", exact: true })
    .selectOption({ index: 1 });
  await page.getByText("Camera settings", { exact: true }).click();
  await page.getByLabel("Loop recorded source").check();
  await page
    .getByRole("combobox", { name: "Compute", exact: true })
    .selectOption("cpu");
  await page.getByLabel("Camera name", { exact: true }).fill("Port camera");
  await page.getByLabel("Project directory (optional)").fill(output);
  await page.getByLabel("Video directory", { exact: true }).fill(video);
  await page.getByLabel("Excel directory", { exact: true }).fill(excel);
  await page.getByText("Camera qualification", {exact:true}).click();
  await page.getByRole("button", {name:"Record 10-second sample"}).click();
  await expect(page.getByText("Sample and inference verified", {exact:true})).toBeVisible({timeout:20000});
  await page.screenshot({path:path.join(output,"camera-check.png"),fullPage:true});
  await page.getByText("Camera qualification", {exact:true}).click();
  await page.getByLabel("Raw video", { exact: true }).check();
  await page
    .getByRole("combobox", { name: "Logging frequency", exact: true })
    .selectOption("0");
  await page.getByRole("button", { name: "Save project", exact: true }).click();
  await expect(page.getByText("Project saved.", { exact: true })).toBeVisible();
  await page.screenshot({
    path: path.join(output, "project.png"),
    fullPage: true,
  });
  await page
    .getByRole("button", { name: "Start monitoring", exact: true })
    .click();
  await expect(
    page.getByRole("heading", { name: "Shelf survey" }),
  ).toBeVisible();
  await expect
    .poll(async () => {
      const runs = await (
        await request.get("/api/projects/runs/active")
      ).json();
      if (!runs.length) return 0;
      const run = await (
        await request.get("/api/projects/runs/" + runs[0].id)
      ).json();
      return run.cameras?.[run.config.cameras[0].id]?.inference_frames ?? 0;
    })
    .toBeGreaterThan(1);
  await page.reload();
  await expect(
    page.getByRole("heading", { name: "Shelf survey" }),
  ).toBeVisible();
  await page.screenshot({
    path: path.join(output, "monitor.png"),
    fullPage: true,
  });
  await page
    .getByRole("button", { name: "Mark observation", exact: true })
    .click();
  await page.getByRole("tab", { name: "Events", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Research observation" }),
  ).toBeVisible();
  await page
    .getByRole("combobox", { name: "Review", exact: true })
    .first()
    .selectOption("acknowledged");
  await page.getByRole("tab", { name: "Monitor", exact: true }).click();
  await page.getByRole("button", { name: "End session", exact: true }).click();
  await expect(
    page.getByText("stopped", { exact: true }).first(),
  ).toBeVisible();
  await page
    .getByRole("tab", { name: "Recordings and Data", exact: true })
    .click();
  await expect(page.getByRole("link", { name: /Data\.xlsx/ })).toBeVisible();
  await page.getByText("Partition observations", {exact:true}).click();
  await page.getByRole("button", {name:"Export or resume"}).click();
  await expect(page.getByText(/manifest\.json/)).toBeVisible();
  await page
    .getByText("Observation integrity and storage", { exact: true })
    .click();
  await expect(
    page.getByRole("columnheader", { name: "Valid zeros" }),
  ).toBeVisible();
  await page
    .getByText("Review recorded imagery and observations", { exact: true })
    .click();
  await expect(page.getByRole("img", { name: /Recorded frame/ })).toBeVisible();
  await page
    .getByRole("button", { name: "Locate", exact: true })
    .first()
    .click();
  await expect(page.getByText(/capture offset .* ms/)).toBeVisible();
  await page.getByRole("button", { name: "Play frame review" }).click();
  for (const [width, height] of [
    [1366, 768],
    [1920, 1080],
  ]) {
    await page.setViewportSize({ width, height });
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth + 1,
      ),
    ).toBeTruthy();
    await page
      .getByRole("img", { name: /Recorded frame/ })
      .scrollIntoViewIfNeeded();
    await page.screenshot({
      path: path.join(output, "review-" + width + ".png"),
    });
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("tab", { name: "Projects", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Projects", exact: true }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth + 1,
    ),
  ).toBeTruthy();
  await page.screenshot({
    path: path.join(output, "project-compact.png"),
    fullPage: true,
  });
});
