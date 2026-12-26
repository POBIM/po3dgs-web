import type { Lang } from "./i18n";

export type ThemeChoice = "system" | "light" | "dark";

export interface StoredPrefs {
  lang: Lang;
  theme: ThemeChoice;
}

const PREFS_KEY = "po3dgs.web.prefs.v1";

const isTheme = (value: unknown): value is ThemeChoice =>
  value === "system" || value === "light" || value === "dark";

export function loadPrefs(): StoredPrefs {
  try {
    const stored = JSON.parse(localStorage.getItem(PREFS_KEY) ?? "{}") as Partial<StoredPrefs>;
    return {
      lang: stored.lang === "th" ? "th" : "en",
      theme: isTheme(stored.theme) ? stored.theme : "system",
    };
  } catch {
    return { lang: "en", theme: "system" };
  }
}

export function savePrefs(prefs: StoredPrefs): void {
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
  } catch {
    // Storage can be full or blocked; the choice then lasts until the page closes.
  }
}

const GPU_HELP_KEY = "po3dgs.web.gpu-help-hidden.v1";

/** Whether the user has seen enough of how to choose the graphics card. */
export function gpuHelpHidden(): boolean {
  try {
    return localStorage.getItem(GPU_HELP_KEY) !== null;
  } catch {
    return false;
  }
}

export function keepGpuHelpHidden(): void {
  try {
    localStorage.setItem(GPU_HELP_KEY, "1");
  } catch {
    // As above.
  }
}

let current: ThemeChoice = "system";

/** Whether the page is dark now. */
export const isDark = (): boolean => document.documentElement.dataset.theme === "dark";

export function applyTheme(choice: ThemeChoice): void {
  current = choice;
  const dark = choice === "dark" || (choice === "system" && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  document.documentElement.style.colorScheme = dark ? "dark" : "light";
}

/** Follow the system's theme, and call `changed` when that changes the page. */
export function onSystemThemeChange(changed: () => void): void {
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (current !== "system") return;
    applyTheme("system");
    changed();
  });
}

export function nextTheme(choice: ThemeChoice): ThemeChoice {
  return choice === "system" ? "light" : choice === "light" ? "dark" : "system";
}

export function readCssVar(name: string, fallback: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}
