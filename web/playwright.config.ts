import path from "node:path";
import { fileURLToPath } from "node:url";

import { defineConfig, devices } from "@playwright/test";

const webRoot = path.dirname(fileURLToPath(import.meta.url));

const address = "127.0.0.1";
const port = Number(process.env.REEFVISION_EDGE_TEST_PORT || 8765);
if (!Number.isInteger(port) || port < 1 || port > 65535)
  throw new Error("Invalid test port");
const base = `http://${address}:${port}`;
const python =
  process.env.REEFVISION_EDGE_TEST_PYTHON ||
  path.resolve(webRoot, "../.venv/Scripts/python.exe");

export default defineConfig({
  testDir: "./tests/e2e",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  use: {
    baseURL: base,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  webServer: {
    command: `"${python}" -m uvicorn reefvision_edge.app:create_app --factory --host ${address} --port ${port}`,
    cwd: webRoot,
    url: base + "/api/health",
    reuseExistingServer: false,
    timeout: 30_000,
    env: {
      ...process.env,
      PYTHONPATH: [path.resolve(webRoot, "../src"), process.env.PYTHONPATH]
        .filter(Boolean)
        .join(path.delimiter),
      REEFVISION_EDGE_DATA_DIR: path.join(webRoot, "test-results", "e2e-data"),
    },
  },
  projects: [
    {
      name: "chromium",
      use: {
        ...devices["Desktop Chrome"],
        viewport: { width: 1440, height: 900 },
      },
    },
  ],
});
