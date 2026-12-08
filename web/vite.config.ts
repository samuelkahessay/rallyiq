import { defineConfig } from "vite";
import preact from "@preact/preset-vite";
import basicSsl from "@vitejs/plugin-basic-ssl";

const useHttps = process.env.VITE_HTTPS === "1";

export default defineConfig({
  plugins: [preact(), ...(useHttps ? [basicSsl()] : [])],
  resolve: {
    conditions: ["onnxruntime-web-use-extern-wasm"],
  },
  worker: {
    format: "es",
  },
  build: {
    target: "es2022",
    sourcemap: false,
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
});
