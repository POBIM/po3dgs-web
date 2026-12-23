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

// More processor cores for placing the cameras, see `public/isolation.js`. The first visit has to load
// the page again for it, at once and only while nobody has touched it; else the next visit has them.
// Safari is left out: its module workers do not start under such a service worker (WebKit bug 322883).
const ISOLATION_SCRIPT = `(function(){try{var w=navigator.serviceWorker,k="po3dgs.isolation",used=false;
if(window.crossOriginIsolated||!w||w.controller||top!==self||/^Apple/.test(navigator.vendor)||sessionStorage.getItem(k))return;
["pointerdown","keydown","dragenter"].forEach(function(e){addEventListener(e,function(){used=true},{once:true,capture:true})});
w.addEventListener("controllerchange",function(){if(!used){sessionStorage.setItem(k,"1");location.reload()}},{once:true});
w.register("${process.env.BASE_PATH ?? ""}/isolation.js").catch(function(){})}catch(e){}})()`;

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={sarabun.variable} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_SCRIPT }} />
        {process.env.NODE_ENV === "production" && <script dangerouslySetInnerHTML={{ __html: ISOLATION_SCRIPT }} />}
      </head>
      <body>{children}</body>
    </html>
  );
}
