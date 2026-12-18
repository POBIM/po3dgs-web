import { useCallback, useSyncExternalStore } from "react";
import { translate, type I18nKey } from "./i18n";
import { studio, type StudioState } from "./session";

/** Read part of the studio's state. `select` must return a value that only changes with it. */
export function useStudio<T>(select: (state: StudioState) => T): T {
  return useSyncExternalStore(
    studio.subscribe,
    () => select(studio.state),
    () => select(studio.state)
  );
}

export type Translate = (key: I18nKey, ...args: Array<string | number>) => string;

export function useT(): Translate {
  const lang = useStudio((s) => s.lang);
  return useCallback((key, ...args) => translate(lang, key, ...args), [lang]);
}
