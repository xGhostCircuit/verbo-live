import { defineConfig } from "@playwright/test";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));

// Isolated engine: temp data dir + known operator token. Uses the locally
// installed Chrome (channel "chrome"), so no browser download is needed.
const dataDir = mkdtempSync(join(tmpdir(), "ct-e2e-"));
writeFileSync(join(dataDir, "operator.token"), "e2e-token");
// Tests must never open this computer's real microphone: automatic input starts off here (it is on by default).
writeFileSync(
  join(dataDir, "settings.json"),
  JSON.stringify({ schema_version: 1, audio_auto: { enabled: false } }),
);
const backend = resolve(here, "../../backend");
export const E2E_TOKEN = "e2e-token";

export default defineConfig({
  testDir: "e2e",
  timeout: 120_000,
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:8799",
    channel: "chrome",
    headless: true,
    viewport: { width: 1440, height: 900 },
  },
  webServer: {
    command: `cd "${backend}" && CT_DATA_DIR="${dataDir}" CT_LISTENER_HOST=127.0.0.1 uv run --no-sync python -m churchtranslate serve --no-browser --port 8799`,
    url: "http://127.0.0.1:8799/api/health",
    timeout: 120_000,
    reuseExistingServer: false,
  },
});
