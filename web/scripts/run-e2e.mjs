#!/usr/bin/env node
/**
 * End-to-end browser verification using Playwright Chromium with a fake camera fed from
 * a synthetic 1920x1080 squash-court Y4M video.
 *
 * Verifies:
 *   1. Zero requests to any third-party origin.
 *   2. Automatic Court Lock reaches "Court locked" and enables Record.
 *   3. Recording for ~3 seconds produces a non-empty file in OPFS ("Recording ready").
 *   4. After a page reload, the recording appears under "Recordings on this phone".
 *   5. Reports measured inference time per frame.
 */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(__dirname, "..");
const DIST_DIR = path.join(WEB_ROOT, "dist");
const Y4M_PATH = path.join(WEB_ROOT, ".cache", "fixtures", "fake_court.y4m");

function findFreePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      server.close(() => resolve(addr.port));
    });
    server.on("error", reject);
  });
}

async function waitForServer(url, timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for preview server at ${url}`);
}

async function main() {
  if (!fs.existsSync(DIST_DIR)) {
    throw new Error(`dist/ not found at ${DIST_DIR}. Run 'npm run build' first.`);
  }
  if (!fs.existsSync(Y4M_PATH)) {
    throw new Error(
      `Fake camera video not found at ${Y4M_PATH}. Generate it with training/court/render_web_fixtures.py.`
    );
  }

  const port = await findFreePort();
  const baseUrl = `http://127.0.0.1:${port}/`;

  const preview = spawn(
    process.execPath,
    [
      path.join(WEB_ROOT, "node_modules", "vite", "bin", "vite.js"),
      "preview",
      "--host",
      "127.0.0.1",
      "--port",
      String(port),
      "--strictPort",
    ],
    {
      cwd: WEB_ROOT,
      stdio: ["ignore", "pipe", "pipe"],
    }
  );

  let browser;
  try {
    await waitForServer(baseUrl);

    browser = await chromium.launch({
      headless: true,
      args: [
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        `--use-file-for-fake-video-capture=${Y4M_PATH}`,
        "--autoplay-policy=no-user-gesture-required",
      ],
    });

    const context = await browser.newContext({
      // Landscape mobile viewport (iPhone Pro Max dimensions).
      viewport: { width: 932, height: 430 },
    });
    const page = await context.newPage();

    const thirdPartyRequests = [];
    const pageErrors = [];
    page.on("request", (req) => {
      const url = req.url();
      if (url.startsWith("data:") || url.startsWith("blob:")) return;
      const parsed = new URL(url);
      if (parsed.origin !== new URL(baseUrl).origin) {
        thirdPartyRequests.push(url);
      }
    });
    page.on("pageerror", (err) => pageErrors.push(err.message));

    await page.goto(`${baseUrl}?debug`, { waitUntil: "networkidle" });
    await page.getByRole("button", { name: "Open camera" }).click();

    const statusChip = page.getByTestId("court-status-chip");
    await statusChip.waitFor({ state: "visible", timeout: 10_000 });

    const lockStart = Date.now();
    await page.waitForFunction(
      () => {
        const el = document.querySelector('[data-testid="court-status-chip"]');
        return el && el.textContent && el.textContent.includes("Court locked");
      },
      null,
      { timeout: 60_000 }
    );
    const timeToLockMs = Date.now() - lockStart;

    const avgInferMs = await statusChip.getAttribute("data-inference-avg-ms");
    const inferCount = await statusChip.getAttribute("data-inference-count");
    const debugLine = await page.getByTestId("court-debug-line").textContent();

    const recordBtn = page.getByTestId("record-button");
    assert.equal(
      await recordBtn.isDisabled(),
      false,
      "Record button must be enabled once Court locked"
    );

    // Record for ~3.2 seconds so at least one 2s timeslice + stop flush writes to OPFS.
    await recordBtn.click();
    await page.getByTestId("stop-button").waitFor({ state: "visible", timeout: 5_000 });
    await page.waitForTimeout(3_200);
    await page.getByTestId("stop-button").click();

    // Verify "Recording ready" panel appears.
    await page
      .getByRole("heading", { name: "Recording ready" })
      .waitFor({ state: "visible", timeout: 10_000 });

    // Reload and verify the recording persists in OPFS and appears in the Start screen list.
    await page.reload({ waitUntil: "networkidle" });
    const savedItem = page.getByTestId("saved-recording-item").first();
    await savedItem.waitFor({ state: "visible", timeout: 10_000 });
    const itemText = await savedItem.textContent();

    assert.ok(
      itemText && !itemText.includes("0 B"),
      `Expected non-empty saved recording in list, got: ${itemText}`
    );
    assert.ok(
      itemText && itemText.includes("Court locked"),
      `Expected Court locked badge on saved recording, got: ${itemText}`
    );

    assert.deepEqual(
      thirdPartyRequests,
      [],
      `Expected zero third-party network requests, saw: ${thirdPartyRequests.join(", ")}`
    );
    assert.deepEqual(
      pageErrors,
      [],
      `Expected zero page errors, saw: ${pageErrors.join("; ")}`
    );

    console.log("E2E PASSED");
    console.log(`  Time to Court Lock: ${(timeToLockMs / 1000).toFixed(2)} s`);
    console.log(
      `  Inference per frame: ${avgInferMs} ms avg across ${inferCount} frames`
    );
    console.log(`  Debug line: ${debugLine}`);
    console.log(`  Persisted recording entry: ${itemText?.replace(/\s+/g, " ").trim()}`);
    console.log(`  Third-party requests: ${thirdPartyRequests.length}`);
  } finally {
    if (browser) await browser.close();
    preview.kill("SIGTERM");
  }
}

main().catch((err) => {
  console.error("E2E FAILED:", err);
  process.exit(1);
});
