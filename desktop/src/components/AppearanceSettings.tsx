import React, { useState } from "react";
import { Check, Monitor, Moon, RotateCcw, Sun } from "lucide-react";
import {
  ACCENT_OPTIONS,
  THEME_REGISTRY,
  type AppearanceMode,
  type ThemeCategory,
  type ThemeDefinition,
} from "../theme/themes";
import { useTheme } from "../theme/ThemeProvider";

type GalleryFilter = "all" | ThemeCategory;

export function AppearanceSettings() {
  const {
    prefs,
    systemCategory,
    effectiveCategory,
    activeTheme,
    activeTokens,
    setMode,
    selectTheme,
    setAccentOverride,
  } = useTheme();

  const [filter, setFilter] = useState<GalleryFilter>(() =>
    prefs.mode === "light" ? "light" : prefs.mode === "dark" ? "dark" : "all"
  );

  const handleModeChange = (nextMode: AppearanceMode) => {
    setMode(nextMode);
    if (nextMode === "dark") setFilter("dark");
    else if (nextMode === "light") setFilter("light");
    else setFilter("all");
  };

  const visibleThemes = THEME_REGISTRY.filter((t) =>
    filter === "all" ? true : t.category === filter
  );

  return (
    <div className="settings-group" data-testid="appearance-settings">
      {/* 1. APPEARANCE MODE */}
      <div className="settings-subgroup">
        <div className="settings-subgroup-title">1. APPEARANCE MODE</div>
        <div className="controls-row">
          <button
            type="button"
            className={prefs.mode === "light" ? "primary-btn" : "secondary-btn"}
            onClick={() => handleModeChange("light")}
          >
            <Sun size={14} /> Light
          </button>
          <button
            type="button"
            className={prefs.mode === "dark" ? "primary-btn" : "secondary-btn"}
            onClick={() => handleModeChange("dark")}
          >
            <Moon size={14} /> Dark
          </button>
          <button
            type="button"
            className={prefs.mode === "system" ? "primary-btn" : "secondary-btn"}
            onClick={() => handleModeChange("system")}
          >
            <Monitor size={14} /> System
          </button>
        </div>
        <div className="settings-note" style={{ marginBottom: 0 }}>
          Active Theme: <strong>{activeTheme.name}</strong> ({effectiveCategory.toUpperCase()})
          {prefs.mode === "system" ? ` · Following OS (${systemCategory})` : ""}
        </div>
      </div>

      {/* 2. THEME GALLERY */}
      <div className="settings-subgroup">
        <div className="appearance-gallery-header">
          <div className="settings-subgroup-title" style={{ marginBottom: 0 }}>
            2. THEME GALLERY ({visibleThemes.length})
          </div>
          <div className="mode-switch" role="tablist" aria-label="Theme Category Filter">
            {(["all", "dark", "light"] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                role="tab"
                aria-selected={filter === tab}
                className={`mode-btn ${filter === tab ? "active" : ""}`}
                style={{ padding: "5px 10px", fontSize: "11px" }}
                onClick={() => setFilter(tab)}
              >
                {tab.toUpperCase()}
              </button>
            ))}
          </div>
        </div>

        <div className="theme-gallery-grid" data-testid="theme-gallery-grid">
          {visibleThemes.map((theme: ThemeDefinition) => {
            const isSelected = activeTheme.id === theme.id;
            const tk = theme.tokens;
            return (
              <button
                key={theme.id}
                type="button"
                data-testid={`theme-card-${theme.id}`}
                className={`theme-card ${isSelected ? "selected" : ""}`}
                onClick={() => selectTheme(theme.id)}
              >
                {/* Miniature UI Preview */}
                <div
                  className="theme-mini-preview"
                  style={{
                    background: tk["--color-app-background"],
                    borderColor: tk["--color-border"],
                  }}
                >
                  <div
                    className="theme-mini-header"
                    style={{
                      background: tk["--color-surface"],
                      borderBottomColor: tk["--color-border-subtle"],
                    }}
                  >
                    <span className="theme-mini-dot" style={{ background: tk["--color-accent"] }} />
                    <span className="theme-mini-dot" style={{ background: tk["--color-success"] }} />
                  </div>
                  <div className="theme-mini-body">
                    <div
                      className="theme-mini-sidebar"
                      style={{
                        background: tk["--color-sidebar-background"],
                        borderRightColor: tk["--color-border-subtle"],
                      }}
                    />
                    <div className="theme-mini-msgs">
                      <div
                        className="theme-mini-msg"
                        style={{
                          background: tk["--color-surface"],
                          borderLeftColor: tk["--color-accent"],
                        }}
                      />
                      <div
                        className="theme-mini-msg"
                        style={{
                          background: tk["--color-surface"],
                          borderLeftColor: tk["--color-success"],
                        }}
                      />
                    </div>
                  </div>
                </div>

                {/* Card Footer */}
                <div className="theme-card-meta">
                  <div className="theme-card-title-row">
                    <span className="theme-card-name">{theme.name}</span>
                    {isSelected && (
                      <span className="theme-selected-badge">
                        <Check size={11} /> ACTIVE
                      </span>
                    )}
                  </div>
                  <div className="theme-card-bottom">
                    <span className="theme-category-tag">{theme.category.toUpperCase()}</span>
                    <div className="theme-palette-strip">
                      <span style={{ background: tk["--color-app-background"] }} />
                      <span style={{ background: tk["--color-surface-secondary"] }} />
                      <span style={{ background: tk["--color-accent"] }} />
                      <span style={{ background: tk["--color-success"] }} />
                    </div>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* 3. ACCENT COLOUR */}
      <div className="settings-subgroup">
        <div className="appearance-gallery-header">
          <div className="settings-subgroup-title" style={{ marginBottom: 0 }}>
            3. ACCENT COLOUR
          </div>
          <button
            type="button"
            className="secondary-btn"
            style={{ padding: "5px 10px", fontSize: "11px" }}
            onClick={() => setAccentOverride(null)}
          >
            <RotateCcw size={12} /> Reset to Theme Default
          </button>
        </div>

        <div className="accent-swatch-grid">
          {ACCENT_OPTIONS.map((acc) => {
            const isActive = prefs.accentOverrideId === acc.id;
            return (
              <button
                key={acc.id}
                type="button"
                data-testid={`accent-${acc.id}`}
                className={`accent-swatch-btn ${isActive ? "selected" : ""}`}
                onClick={() => setAccentOverride(acc.id)}
              >
                <span className="accent-swatch-box" style={{ background: acc.hex }} />
                <span>{acc.name}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* 4. LIVE THEME PREVIEW */}
      <div className="settings-subgroup">
        <div className="settings-subgroup-title">4. LIVE THEME PREVIEW</div>
        <div
          className="live-preview-shell"
          style={{
            background: activeTokens["--color-app-background"],
            color: activeTokens["--color-text-primary"],
            borderColor: activeTokens["--color-border"],
          }}
        >
          <div
            className="live-preview-header"
            style={{
              background: activeTokens["--color-surface"],
              borderBottomColor: activeTokens["--color-border"],
            }}
          >
            <strong style={{ fontSize: "11px", letterSpacing: "0.08em" }}>ONLY MEHEK</strong>
            <span
              className="live-preview-status"
              style={{
                borderColor: activeTokens["--color-success"],
                color: activeTokens["--color-success"],
              }}
            >
              ONLINE · {activeTheme.name.toUpperCase()}
            </span>
          </div>
          <div className="live-preview-body">
            <div
              className="live-preview-sidebar"
              style={{
                background: activeTokens["--color-sidebar-background"],
                borderRightColor: activeTokens["--color-border-subtle"],
                color: activeTokens["--color-text-muted"],
              }}
            >
              <div style={{ color: activeTokens["--color-accent"], fontWeight: 700 }}>OBLIQUE AI</div>
              <div>RUNTIME: OK</div>
            </div>
            <div className="live-preview-main">
              <div
                className="live-preview-msg"
                style={{
                  background: activeTokens["--color-user-message-bg"],
                  borderColor: activeTokens["--color-border-subtle"],
                  borderLeftColor: activeTokens["--color-accent"],
                }}
              >
                <span style={{ color: activeTokens["--color-accent"], fontWeight: 700 }}>SOMU:</span>{" "}
                Check system status
              </div>
              <div
                className="live-preview-msg"
                style={{
                  background: activeTokens["--color-assistant-message-bg"],
                  borderColor: activeTokens["--color-border-subtle"],
                  borderLeftColor: activeTokens["--color-success"],
                }}
              >
                <span style={{ color: activeTokens["--color-success"], fontWeight: 700 }}>MEHEK:</span>{" "}
                All local systems are ready.
              </div>
              <div className="live-preview-actions">
                <div
                  className="live-preview-input"
                  style={{
                    background: activeTokens["--color-input-background"],
                    borderColor: activeTokens["--color-border"],
                    color: activeTokens["--color-text-muted"],
                  }}
                >
                  Type a command...
                </div>
                <span
                  className="live-preview-btn"
                  style={{
                    background: activeTokens["--color-accent"],
                    color: activeTokens["--color-accent-foreground"],
                  }}
                >
                  Send
                </span>
                <span
                  className="live-preview-btn"
                  style={{
                    background: activeTokens["--color-surface-secondary"],
                    color: activeTokens["--color-text-primary"],
                    border: `1px solid ${activeTokens["--color-border"]}`,
                  }}
                >
                  Secondary
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
