#!/usr/bin/env node
/**
 * Copy onnxruntime-web's WASM runtime files from node_modules into web/public/ort/
 * (git-ignored) so the browser loads them from the site's own origin with no CDN requests.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const WEB_ROOT = path.resolve(__dirname, "..");
const ORT_DIST = path.join(WEB_ROOT, "node_modules", "onnxruntime-web", "dist");
const DEST_DIR = path.join(WEB_ROOT, "public", "ort");

// Only copy the standard SIMD WASM runtime (not the larger JSEP/WebGPU or training bundles),
// keeping the deployed site small while serving everything from same-origin.
const WANTED_FILES = [
  "ort-wasm-simd-threaded.wasm",
  "ort-wasm-simd-threaded.mjs",
];

if (!fs.existsSync(ORT_DIST)) {
  console.error(`error: ${ORT_DIST} not found; run npm install first`);
  process.exit(1);
}

fs.mkdirSync(DEST_DIR, { recursive: true });

let copied = 0;
for (const name of WANTED_FILES) {
  const src = path.join(ORT_DIST, name);
  if (!fs.existsSync(src)) {
    throw new Error(`Expected ORT file missing: ${src}`);
  }
  const dst = path.join(DEST_DIR, name);
  fs.copyFileSync(src, dst);
  copied++;
}

console.log(`Copied ${copied} ONNX Runtime WASM asset(s) to ${path.relative(WEB_ROOT, DEST_DIR)}`);
