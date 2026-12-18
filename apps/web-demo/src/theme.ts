import type { Lang } from "./i18n.js";

export type ThemeChoice = "system" | "light" | "dark";

export interface StoredPrefs {
  lang: Lang;
  theme: ThemeChoice;
}

const PREFS_KEY = "po3dgs.web.prefs.v1";

const mediaQuery =
  typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-color-scheme: dark)")
    : null;

let currentChoice: ThemeChoice = "system";

export function loadPrefs(): StoredPrefs {
  const fallback: StoredPrefs = { lang: "th", theme: "system" };
  try {
    const raw = localStorage.getItem(PREFS_KEY);
    if (!raw) return fallback;
    const parsed = JSON.parse(raw) as Partial<StoredPrefs>;
    const lang: Lang = parsed.lang === "en" ? "en" : "th";
    const theme: ThemeChoice =
      parsed.theme === "light" || parsed.theme === "dark" || parsed.theme === "system"
        ? parsed.theme
        : "system";
    return { lang, theme };
  } catch {
    return fallback;
  }
}

export function savePrefs(prefs: StoredPrefs): void {
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage quota / privacy mode errors.
  }
}

export function getThemeChoice(): ThemeChoice {
  return currentChoice;
}

export function resolveEffectiveTheme(choice: ThemeChoice = currentChoice): "light" | "dark" {
  if (choice === "light" || choice === "dark") return choice;
  return mediaQuery?.matches ? "dark" : "light";
}

export function applyTheme(choice: ThemeChoice): void {
  currentChoice = choice;
  const resolved = resolveEffectiveTheme(choice);
  document.documentElement.dataset.theme = resolved;
  document.documentElement.style.colorScheme = resolved;
}

export function cycleTheme(choice: ThemeChoice = currentChoice): ThemeChoice {
  if (choice === "system") return "light";
  if (choice === "light") return "dark";
  return "system";
}

export function onSystemThemeChange(cb: () => void): void {
  mediaQuery?.addEventListener("change", () => {
    if (currentChoice === "system") {
      applyTheme("system");
      cb();
    }
  });
}

export function readCssVar(name: string, fallback: string): string {
  const val = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return val || fallback;
}
