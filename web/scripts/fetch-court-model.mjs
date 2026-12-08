#!/usr/bin/env node
/**
 * Download the pinned court keypoint ONNX model and config from Hugging Face,
 * verify the SHA-256 hash and the heatmap-v1 contract, and place them in
 * web/public/models/ (git-ignored).
 *
 * Mirrors scripts/fetch-court-model for the iOS app.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(__dirname, "..");
const DEST_DIR = path.join(WEB_ROOT, "public", "models");

// Pinned release and SHA-256 of model.onnx. Change both together to ship a new model.
const REPO = "skahessay/squash-court-keypoint-s";
const VERSION = "v0.1";
const EXPECTED_MODEL_SHA256 =
  "c834c2fe00ae4677ed314f5f5ff043deda6ece52136a219b10dc7e07cd45bf2d";

const EXPECTED_CONTRACT = "heatmap-v1";
const EXPECTED_LANDMARKS = [
  "front_left",
  "front_right",
  "short_left_wall",
  "short_left_outer",
  "t_point",
  "short_right_outer",
  "short_right_wall",
  "service_left_rear",
  "service_center_rear",
  "service_right_rear",
];

function urlFor(filename) {
  return `https://huggingface.co/${REPO}/resolve/${VERSION}/${filename}`;
}

function sha256File(filePath) {
  const hash = crypto.createHash("sha256");
  hash.update(fs.readFileSync(filePath));
  return hash.digest("hex");
}

function sha256Buffer(buffer) {
  return crypto.createHash("sha256").update(buffer).digest("hex");
}

async function fetchBuffer(url) {
  let lastError;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const response = await fetch(url, { redirect: "follow" });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status} ${response.statusText} for ${url}`);
      }
      return Buffer.from(await response.arrayBuffer());
    } catch (error) {
      lastError = error;
      if (attempt < 3) {
        await new Promise((resolve) => setTimeout(resolve, attempt * 1000));
      }
    }
  }
  throw lastError;
}

function validateConfig(config) {
  if (config.contract !== EXPECTED_CONTRACT) {
    throw new Error(
      `config.json contract is ${JSON.stringify(config.contract)}, expected ${JSON.stringify(EXPECTED_CONTRACT)}`
    );
  }
  if (
    !Array.isArray(config.landmarks) ||
    config.landmarks.length !== EXPECTED_LANDMARKS.length ||
    config.landmarks.some((name, index) => name !== EXPECTED_LANDMARKS[index])
  ) {
    throw new Error(
      `config.json landmarks mismatch: got ${JSON.stringify(config.landmarks)}`
    );
  }
  if (typeof config.input_size !== "number" || config.input_size <= 0) {
    throw new Error(`config.json invalid input_size: ${JSON.stringify(config.input_size)}`);
  }
  if (
    typeof config.heatmap_size !== "number" ||
    config.heatmap_size <= 0 ||
    config.input_size % config.heatmap_size !== 0
  ) {
    throw new Error(`config.json invalid heatmap_size: ${JSON.stringify(config.heatmap_size)}`);
  }
}

async function main() {
  fs.mkdirSync(DEST_DIR, { recursive: true });
  const modelPath = path.join(DEST_DIR, "model.onnx");
  const configPath = path.join(DEST_DIR, "config.json");

  if (fs.existsSync(modelPath) && fs.existsSync(configPath)) {
    const existingHash = sha256File(modelPath);
    if (existingHash === EXPECTED_MODEL_SHA256) {
      const config = JSON.parse(fs.readFileSync(configPath, "utf8"));
      validateConfig(config);
      console.log(`Court model ${VERSION} already installed and verified in ${path.relative(WEB_ROOT, DEST_DIR)}`);
      return;
    }
  }

  console.log(`Downloading court model ${VERSION} from ${REPO}...`);
  const [configBuf, sumsBuf, modelBuf] = await Promise.all([
    fetchBuffer(urlFor("config.json")),
    fetchBuffer(urlFor("SHA256SUMS")),
    fetchBuffer(urlFor("model.onnx")),
  ]);

  const actualModelHash = sha256Buffer(modelBuf);
  if (actualModelHash !== EXPECTED_MODEL_SHA256) {
    throw new Error(
      `model.onnx SHA-256 mismatch: got ${actualModelHash}, expected ${EXPECTED_MODEL_SHA256}`
    );
  }

  // Cross-check config.json and model.onnx against the release's SHA256SUMS.
  const sums = new Map();
  for (const line of sumsBuf.toString("utf8").split(/\r?\n/)) {
    const match = line.trim().match(/^([0-9a-f]{64})\s+(\S+)$/i);
    if (match) {
      sums.set(match[2], match[1].toLowerCase());
    }
  }
  if (sums.has("model.onnx") && sums.get("model.onnx") !== actualModelHash) {
    throw new Error("model.onnx hash does not match SHA256SUMS");
  }
  if (sums.has("config.json") && sums.get("config.json") !== sha256Buffer(configBuf)) {
    throw new Error("config.json hash does not match SHA256SUMS");
  }

  const config = JSON.parse(configBuf.toString("utf8"));
  validateConfig(config);

  const tmpModel = `${modelPath}.tmp`;
  const tmpConfig = `${configPath}.tmp`;
  fs.writeFileSync(tmpModel, modelBuf);
  fs.writeFileSync(tmpConfig, configBuf);
  fs.renameSync(tmpModel, modelPath);
  fs.renameSync(tmpConfig, configPath);

  console.log(
    `Installed court model ${VERSION} (${modelBuf.length} bytes, contract=${config.contract}) in ${path.relative(WEB_ROOT, DEST_DIR)}`
  );
}

main().catch((error) => {
  console.error(`error: ${error instanceof Error ? error.message : String(error)}`);
  process.exit(1);
});
