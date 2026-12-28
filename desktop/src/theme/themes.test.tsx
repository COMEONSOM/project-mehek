import React from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  ACCENT_OPTIONS,
  DEFAULT_DARK_THEME_ID,
  DEFAULT_LIGHT_THEME_ID,
  THEME_REGISTRY,
} from "./themes";
import {
  APPEARANCE_STORAGE_KEY,
  ThemeProvider,
  bootstrapSavedTheme,
  loadAppearancePreferences,
  useTheme,
} from "./ThemeProvider";

function parseHexRgb(hex: string): [number, number, number] | null {
  const m = /^#([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return null;
  const n = parseInt(m[1], 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function relativeLuminance(rgb: [number, number, number]): number {
  const [r, g, b] = rgb.map((c) => {
    const s = c / 255;
    return s <= 0.03928 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastRatio(hex1: string, hex2: string): number {
  const rgb1 = parseHexRgb(hex1);
  const rgb2 = parseHexRgb(hex2);
  if (!rgb1 || !rgb2) return 0;
  const l1 = relativeLuminance(rgb1);
  const l2 = relativeLuminance(rgb2);
  const hi = Math.max(l1, l2);
  const lo = Math.min(l1, l2);
  return (hi + 0.05) / (lo + 0.05);
}

function Probe() {
  const { prefs, activeTheme, effectiveCategory, setMode, selectTheme, setAccentOverride } =
    useTheme();
  return (
    <div>
      <span data-testid="probe-theme">{activeTheme.id}</span>
      <span data-testid="probe-mode">{prefs.mode}</span>
      <span data-testid="probe-cat">{effectiveCategory}</span>
      <span data-testid="probe-accent">{prefs.accentOverrideId || "default"}</span>
      <button onClick={() => setMode("light")}>mode-light</button>
      <button onClick={() => setMode("dark")}>mode-dark</button>
      <button onClick={() => setMode("system")}>mode-system</button>
      <button onClick={() => selectTheme("dracula")}>pick-dracula</button>
      <button onClick={() => selectTheme("solarized-light")}>pick-solarized-light</button>
      <button onClick={() => setAccentOverride("mint")}>accent-mint</button>
      <button onClick={() => setAccentOverride(null)}>accent-reset</button>
    </div>
  );
}

describe("Only Mehek Multi-Theme Registry & ThemeProvider", () => {
  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.removeAttribute("data-theme");
    document.documentElement.style.cssText = "";
  });

  it("registers 10 dark and 8 light themes with complete tokens and WCAG AA contrast", () => {
    const dark = THEME_REGISTRY.filter((t) => t.category === "dark");
    const light = THEME_REGISTRY.filter((t) => t.category === "light");
    expect(dark).toHaveLength(10);
    expect(light).toHaveLength(8);
    expect(ACCENT_OPTIONS).toHaveLength(6);

    for (const theme of THEME_REGISTRY) {
      for (const [key, val] of Object.entries(theme.tokens)) {
        expect(val, `${theme.id} missing ${key}`).toBeTruthy();
      }
      const ratioBg = contrastRatio(
        theme.tokens["--color-text-primary"],
        theme.tokens["--color-app-background"]
      );
      const ratioSurface = contrastRatio(
        theme.tokens["--color-text-primary"],
        theme.tokens["--color-surface"]
      );
      expect(ratioBg, `${theme.id} primary text vs bg contrast`).toBeGreaterThanOrEqual(4.5);
      expect(ratioSurface, `${theme.id} primary text vs surface contrast`).toBeGreaterThanOrEqual(4.5);
    }
  });

  it("handles corrupted or invalid saved theme IDs safely", () => {
    window.localStorage.setItem(APPEARANCE_STORAGE_KEY, "{not-json");
    expect(loadAppearancePreferences().darkThemeId).toBe(DEFAULT_DARK_THEME_ID);

    window.localStorage.setItem(
      APPEARANCE_STORAGE_KEY,
      JSON.stringify({ mode: "light", darkThemeId: "nonexistent", lightThemeId: "missing" })
    );
    const loaded = loadAppearancePreferences();
    expect(loaded.darkThemeId).toBe(DEFAULT_DARK_THEME_ID);
    expect(loaded.lightThemeId).toBe(DEFAULT_LIGHT_THEME_ID);
  });

  it("persists theme, preserves separate dark/light selections, and supports accent overrides", () => {
    render(
      <ThemeProvider>
        <Probe />
      </ThemeProvider>
    );

    expect(screen.getByTestId("probe-theme")).toHaveTextContent("openroot-dark");

    fireEvent.click(screen.getByText("pick-dracula"));
    expect(screen.getByTestId("probe-theme")).toHaveTextContent("dracula");
    expect(document.documentElement.getAttribute("data-theme")).toBe("dracula");

    fireEvent.click(screen.getByText("pick-solarized-light"));
    expect(screen.getByTestId("probe-theme")).toHaveTextContent("solarized-light");
    expect(screen.getByTestId("probe-cat")).toHaveTextContent("light");

    // Switching back to dark restores saved dark theme (dracula)
    fireEvent.click(screen.getByText("mode-dark"));
    expect(screen.getByTestId("probe-theme")).toHaveTextContent("dracula");

    // Accent override & reset
    fireEvent.click(screen.getByText("accent-mint"));
    expect(screen.getByTestId("probe-accent")).toHaveTextContent("mint");
    expect(document.documentElement.style.getPropertyValue("--color-accent")).toBe("#19B885");

    fireEvent.click(screen.getByText("accent-reset"));
    expect(screen.getByTestId("probe-accent")).toHaveTextContent("default");

    // Startup bootstrap restores persisted dracula before render
    document.documentElement.removeAttribute("data-theme");
    bootstrapSavedTheme();
    expect(document.documentElement.getAttribute("data-theme")).toBe("dracula");
  });

  it("follows OS prefers-color-scheme changes in System mode", () => {
    let changeHandler: ((e: MediaQueryListEvent) => void) | null = null;
    Object.defineProperty(window, "matchMedia", {
      writable: true,
      value: vi.fn().mockImplementation(() => ({
        matches: true, // starts dark
        addEventListener: (_evt: string, cb: (e: MediaQueryListEvent) => void) => {
          changeHandler = cb;
        },
        removeEventListener: vi.fn(),
      })),
    });

    render(
      <ThemeProvider>
        <Probe />
      </ThemeProvider>
    );

    fireEvent.click(screen.getByText("mode-system"));
    expect(screen.getByTestId("probe-cat")).toHaveTextContent("dark");

    act(() => {
      changeHandler?.({ matches: false } as MediaQueryListEvent);
    });
    expect(screen.getByTestId("probe-cat")).toHaveTextContent("light");
    expect(screen.getByTestId("probe-theme")).toHaveTextContent("openroot-light");
  });
});
