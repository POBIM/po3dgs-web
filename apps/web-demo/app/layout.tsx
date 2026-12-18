import type { Metadata } from "next";
import { Sarabun } from "next/font/google";
import type { ReactNode } from "react";
import "./globals.css";
import "./styles/process.css";
import "./styles/projects.css";
import "./styles/report.css";
import "./styles/resources.css";
import "./styles/viewer.css";

// Downloaded at build time and served with the app: visitors make no request to Google.
const sarabun = Sarabun({ subsets: ["latin", "thai"], weight: ["400", "600", "700"], variable: "--font-sarabun" });

export const metadata: Metadata = {
  title: "ProBIM Splat — PO3DGS Web (WebGPU + WASM)",
  description: "Photos or video to a 3D Gaussian Splatting model, entirely in your browser.",
};

// Set the theme before the first paint; `lib/theme.ts` takes over once the studio has loaded.
const THEME_SCRIPT = `try{var p=JSON.parse(localStorage.getItem("po3dgs.web.prefs.v1")||"{}").theme;
document.documentElement.dataset.theme=p==="dark"||p!=="light"&&matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light"}catch(e){}`;

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={sarabun.variable} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
      </head>
      <body>{children}</body>
    </html>
  );
}
