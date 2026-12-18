import { defineConfig } from "vite";

export default defineConfig({
  server: {
    fs: {
      allow: ["../.."],
    },
  },
  optimizeDeps: {
    exclude: ["@po3dgs/web-sdk"],
  },
});
