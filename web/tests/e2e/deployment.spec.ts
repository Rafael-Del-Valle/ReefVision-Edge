import path from "node:path";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { expect, test } from "@playwright/test";

const home = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../..",
);

test("a researcher registers a package, applies its settings and restores the saved camera", async ({
  page,
  request,
}) => {
  const clip = await readFile(path.join(home, "web/.e2e-fixtures/reef.avi"));
  const media = await (
    await request.post("/api/sources/video", {
      multipart: {
        video: { name: "approval.avi", mimeType: "video/avi", buffer: clip },
      },
    })
  ).json();
  const project = await (
    await request.post("/api/projects", {
      data: {
        name: "Exchange camera approval",
        video_dir: home,
        excel_dir: home,
        cameras: [
          {
            id: "review",
            name: "Review stream",
            source_id: media.id,
            model_id: null,
            confidence_threshold: 0.37,
            iou_threshold: 0.61,
            profile: "full_frame",
          },
        ],
      },
    })
  ).json();
  await page.goto("/");
  await page.getByRole("tab", { name: "Models", exact: true }).click();
  await page
    .getByLabel("Deployment ZIP")
    .setInputFiles(path.join(home, "web/.e2e-fixtures/deployment.zip"));
  const registered = page.waitForResponse(
    (r) =>
      r.url().endsWith("/api/models/exchange") &&
      r.request().method() === "POST",
  );
  await page
    .getByRole("button", { name: "Register deployment", exact: true })
    .click();
  const response = await registered;
  expect(response.status()).toBe(201);
  const model = await response.json();
  const get = async () =>
    (await request.get("/api/projects/" + project.id)).json();
  expect((await get()).cameras[0].model_id).toBeNull();
  await page.getByRole("tab", { name: "Projects", exact: true }).click();
  await page.getByRole("button", { name: /Exchange camera approval/ }).click();
  await page
    .getByRole("combobox", { name: "Model", exact: true })
    .selectOption(model.id);
  await page.getByText("Advanced recording and event rules", {exact:true}).click();
  await page.getByLabel("Batch compatible camera pairs").check();
  await page.getByLabel("Maximum batch wait (ms)").fill("15");
  await page.getByRole("button", { name: "Save project", exact: true }).click();
  await expect
    .poll(async () => (await get()).cameras[0].model_id)
    .toBe(model.id);
  expect(await get()).toMatchObject({batch_compatible_cameras:true,batch_wait_ms:15});
  expect((await get()).cameras[0]).toMatchObject({
    profile: "thesis_tiling",
    tile_width: 1920,
    tile_height: 1344,
    tile_overlap: 0.4,
    confidence_threshold: 0.5,
    iou_threshold: 0.45,
  });
  page.once("dialog", (dialog) => dialog.accept());
  await page
    .getByRole("button", { name: "Restore previous model", exact: true })
    .click();
  await expect.poll(async () => (await get()).cameras[0].model_id).toBeNull();
  expect((await get()).cameras[0]).toMatchObject({
    profile: "full_frame",
    confidence_threshold: 0.37,
    iou_threshold: 0.61,
  });
});
