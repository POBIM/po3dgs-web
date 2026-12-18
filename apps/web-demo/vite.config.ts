import { defineConfig } from "vite";

export default defineConfig({
  base: process.env.VITE_BASE || "/",
  worker: {
    format: "es",
  },
  server: {
    fs: {
      allow: ["../.."],
    },
  },
  optimizeDeps: {
    exclude: ["@po3dgs/web-sdk"],
  },
});
