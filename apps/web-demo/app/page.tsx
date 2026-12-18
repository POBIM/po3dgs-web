"use client";

import dynamic from "next/dynamic";

// WebGPU, WASM and the saved preferences only exist in the browser, so nothing of the studio is
// rendered at build time.
const Studio = dynamic(() => import("../components/studio"), { ssr: false });

export default function Home() {
  return <Studio />;
}
