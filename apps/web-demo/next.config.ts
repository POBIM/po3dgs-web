import type { NextConfig } from "next";

const config: NextConfig = {
  // Plain files in `out/`: there is no server, everything runs in the visitor's browser.
  output: "export",
  // GitHub Pages serves the app under the name of the repository.
  basePath: process.env.BASE_PATH || undefined,
  transpilePackages: ["@po3dgs/web-sdk"],
  // The default corner covers the end of the navigation rail.
  devIndicators: { position: "bottom-right" },
};

export default config;
