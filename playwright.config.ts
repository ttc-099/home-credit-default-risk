import { defineConfig, devices } from "@playwright/test";

// runs against the published GitHub Pages site by default. CDRM_BASE_URL points it somewhere
// else, for example http://127.0.0.1:8000/ from a local `python3 -m http.server` while editing.
import { ORIGIN } from "./e2e/paths";
const baseURL = ORIGIN;

export default defineConfig({
  testDir: "./e2e/tests",
  timeout: 30_000,
  fullyParallel: false,
  workers: 2,
  retries: 0,
  reporter: [["list"], ["html", { open: "never" }]],
  use: {
    baseURL,
    viewport: { width: 1280, height: 800 },
    trace: "retain-on-failure",
  },
  projects: [
    { name: "desktop" },
    { name: "phone", use: { ...devices["Pixel 5"] } },
  ],
});
