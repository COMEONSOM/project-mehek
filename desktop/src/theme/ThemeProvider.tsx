import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import {
  DEFAULT_DARK_THEME_ID,
  DEFAULT_LIGHT_THEME_ID,
  THEME_REGISTRY,
  getAccentById,
  getThemeById,
  resolveThemeTokens,
  type AppearanceMode,
  type ThemeCategory,
  type ThemeDefinition,
  type ThemeTokens,
} from "./themes";

export const APPEARANCE_STORAGE_KEY = "mehek_appearance_v1";

export interface AppearancePreferences {
  mode: AppearanceMode;
  darkThemeId: string;
  lightThemeId: string;
  accentOverrideId: string | null;
}

const DEFAULT_PREFS: AppearancePreferences = {
  mode: "dark",
  darkThemeId: DEFAULT_DARK_THEME_ID,
  lightThemeId: DEFAULT_LIGHT_THEME_ID,
  accentOverrideId: null,
};

function getSystemCategory(): ThemeCategory {
  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  return "dark";
}

export function loadAppearancePreferences(): AppearancePreferences {
  try {
    const raw = window.localStorage.getItem(APPEARANCE_STORAGE_KEY);
    if (!raw) return { ...DEFAULT_PREFS };
    const parsed = JSON.parse(raw) as Partial<AppearancePreferences>;
    const mode: AppearanceMode =
      parsed.mode === "light" || parsed.mode === "dark" || parsed.mode === "system"
        ? parsed.mode
        : "dark";

    const darkCandidate = getThemeById(parsed.darkThemeId);
    const darkThemeId =
      darkCandidate && darkCandidate.category === "dark"
        ? darkCandidate.id
        : DEFAULT_DARK_THEME_ID;

    const lightCandidate = getThemeById(parsed.lightThemeId);
    const lightThemeId =
      lightCandidate && lightCandidate.category === "light"
        ? lightCandidate.id
        : DEFAULT_LIGHT_THEME_ID;

    const accentOverrideId = getAccentById(parsed.accentOverrideId)?.id ?? null;
    return { mode, darkThemeId, lightThemeId, accentOverrideId };
  } catch {
    return { ...DEFAULT_PREFS };
  }
}

export function applyThemeTokensToDom(theme: ThemeDefinition, tokens: ThemeTokens): void {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  root.setAttribute("data-theme", theme.id);
  root.setAttribute("data-theme-category", theme.category);
  for (const [prop, val] of Object.entries(tokens)) {
    root.style.setProperty(prop, val);
  }
}

export function bootstrapSavedTheme(): void {
  const prefs = loadAppearancePreferences();
  const effectiveCategory: ThemeCategory =
    prefs.mode === "system" ? getSystemCategory() : prefs.mode;
  const activeId = effectiveCategory === "light" ? prefs.lightThemeId : prefs.darkThemeId;
  const theme = getThemeById(activeId) || THEME_REGISTRY[0];
  const tokens = resolveThemeTokens(theme, prefs.accentOverrideId);
  applyThemeTokensToDom(theme, tokens);
}

interface ThemeContextValue {
  prefs: AppearancePreferences;
  systemCategory: ThemeCategory;
  effectiveCategory: ThemeCategory;
  activeTheme: ThemeDefinition;
  activeTokens: ThemeTokens;
  setMode: (mode: AppearanceMode) => void;
  selectTheme: (themeId: string) => void;
  setAccentOverride: (accentId: string | null) => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [prefs, setPrefs] = useState<AppearancePreferences>(() => loadAppearancePreferences());
  const [systemCategory, setSystemCategory] = useState<ThemeCategory>(() => getSystemCategory());

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const listener = (e: MediaQueryListEvent) => {
      setSystemCategory(e.matches ? "dark" : "light");
    };
    if (typeof mq.addEventListener === "function") {
      mq.addEventListener("change", listener);
      return () => mq.removeEventListener("change", listener);
    }
    return undefined;
  }, []);

  const effectiveCategory: ThemeCategory =
    prefs.mode === "system" ? systemCategory : prefs.mode;

  const activeTheme = useMemo(() => {
    const id = effectiveCategory === "light" ? prefs.lightThemeId : prefs.darkThemeId;
    return getThemeById(id) || THEME_REGISTRY[0];
  }, [effectiveCategory, prefs.darkThemeId, prefs.lightThemeId]);

  const activeTokens = useMemo(
    () => resolveThemeTokens(activeTheme, prefs.accentOverrideId),
    [activeTheme, prefs.accentOverrideId]
  );

  useEffect(() => {
    applyThemeTokensToDom(activeTheme, activeTokens);
    try {
      window.localStorage.setItem(APPEARANCE_STORAGE_KEY, JSON.stringify(prefs));
    } catch {
      // ignore storage quota errors
    }
  }, [activeTheme, activeTokens, prefs]);

  const setMode = useCallback((mode: AppearanceMode) => {
    setPrefs((prev) => ({ ...prev, mode }));
  }, []);

  const selectTheme = useCallback((themeId: string) => {
    const target = getThemeById(themeId);
    if (!target) return;
    setPrefs((prev) => {
      if (target.category === "dark") {
        return {
          ...prev,
          mode: prev.mode === "system" ? "system" : "dark",
          darkThemeId: target.id,
        };
      }
      return {
        ...prev,
        mode: prev.mode === "system" ? "system" : "light",
        lightThemeId: target.id,
      };
    });
  }, []);

  const setAccentOverride = useCallback((accentId: string | null) => {
    const valid = accentId ? getAccentById(accentId)?.id ?? null : null;
    setPrefs((prev) => ({ ...prev, accentOverrideId: valid }));
  }, []);

  const value = useMemo<ThemeContextValue>(
    () => ({
      prefs,
      systemCategory,
      effectiveCategory,
      activeTheme,
      activeTokens,
      setMode,
      selectTheme,
      setAccentOverride,
    }),
    [prefs, systemCategory, effectiveCategory, activeTheme, activeTokens, setMode, selectTheme, setAccentOverride]
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used inside ThemeProvider");
  }
  return ctx;
}
