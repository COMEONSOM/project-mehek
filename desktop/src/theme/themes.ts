export type AppearanceMode = "dark" | "light" | "system";
export type ThemeCategory = "dark" | "light";

export interface ThemeTokens {
  "--color-app-background": string;
  "--color-sidebar-background": string;
  "--color-panel-background": string;
  "--color-surface": string;
  "--color-surface-secondary": string;
  "--color-surface-hover": string;
  "--color-input-background": string;
  "--color-text-primary": string;
  "--color-text-secondary": string;
  "--color-text-muted": string;
  "--color-text-inverse": string;
  "--color-border": string;
  "--color-border-subtle": string;
  "--color-divider": string;
  "--color-accent": string;
  "--color-accent-hover": string;
  "--color-accent-muted": string;
  "--color-accent-foreground": string;
  "--color-success": string;
  "--color-warning": string;
  "--color-danger": string;
  "--color-info": string;
  "--color-user-message-bg": string;
  "--color-assistant-message-bg": string;
  "--color-system-message-bg": string;
  "--color-code-bg": string;
  "--color-scrollbar-thumb": string;
  "--color-grid-line": string;
}

export interface ThemeDefinition {
  id: string;
  name: string;
  category: ThemeCategory;
  description: string;
  tokens: ThemeTokens;
}

export interface AccentOption {
  id: string;
  name: string;
  hex: string;
  hoverHex: string;
  mutedHex: string;
  foregroundHex: string;
}

export const ACCENT_OPTIONS: AccentOption[] = [
  {
    id: "openroot-blue",
    name: "Openroot Blue",
    hex: "#4169E1",
    hoverHex: "#3457C5",
    mutedHex: "rgba(65, 105, 225, 0.16)",
    foregroundHex: "#FFFFFF",
  },
  {
    id: "mint",
    name: "Mint",
    hex: "#19B885",
    hoverHex: "#149E72",
    mutedHex: "rgba(25, 184, 133, 0.16)",
    foregroundHex: "#FFFFFF",
  },
  {
    id: "violet",
    name: "Violet",
    hex: "#7A63F5",
    hoverHex: "#654EE0",
    mutedHex: "rgba(122, 99, 245, 0.16)",
    foregroundHex: "#FFFFFF",
  },
  {
    id: "amber",
    name: "Amber",
    hex: "#D97706",
    hoverHex: "#B45309",
    mutedHex: "rgba(217, 119, 6, 0.16)",
    foregroundHex: "#FFFFFF",
  },
  {
    id: "coral",
    name: "Coral",
    hex: "#E55335",
    hoverHex: "#C74126",
    mutedHex: "rgba(229, 83, 53, 0.16)",
    foregroundHex: "#FFFFFF",
  },
  {
    id: "cyan",
    name: "Cyan",
    hex: "#0891B2",
    hoverHex: "#0E7490",
    mutedHex: "rgba(8, 145, 178, 0.16)",
    foregroundHex: "#FFFFFF",
  },
];

function makeDarkTheme(
  id: string,
  name: string,
  description: string,
  cfg: {
    bg: string;
    sidebar: string;
    panel: string;
    surface: string;
    surface2: string;
    hover: string;
    input: string;
    text: string;
    text2: string;
    muted: string;
    border: string;
    borderSubtle: string;
    accent: string;
    accentHover: string;
    accentMuted: string;
    accentFg?: string;
    success?: string;
    warning?: string;
    danger?: string;
    info?: string;
    sysBg?: string;
  }
): ThemeDefinition {
  return {
    id,
    name,
    category: "dark",
    description,
    tokens: {
      "--color-app-background": cfg.bg,
      "--color-sidebar-background": cfg.sidebar,
      "--color-panel-background": cfg.panel,
      "--color-surface": cfg.surface,
      "--color-surface-secondary": cfg.surface2,
      "--color-surface-hover": cfg.hover,
      "--color-input-background": cfg.input,
      "--color-text-primary": cfg.text,
      "--color-text-secondary": cfg.text2,
      "--color-text-muted": cfg.muted,
      "--color-text-inverse": "#101319",
      "--color-border": cfg.border,
      "--color-border-subtle": cfg.borderSubtle,
      "--color-divider": cfg.borderSubtle,
      "--color-accent": cfg.accent,
      "--color-accent-hover": cfg.accentHover,
      "--color-accent-muted": cfg.accentMuted,
      "--color-accent-foreground": cfg.accentFg || "#FFFFFF",
      "--color-success": cfg.success || "#35D3A1",
      "--color-warning": cfg.warning || "#FFC72C",
      "--color-danger": cfg.danger || "#FF6B4A",
      "--color-info": cfg.info || "#7A63F5",
      "--color-user-message-bg": cfg.surface,
      "--color-assistant-message-bg": cfg.surface,
      "--color-system-message-bg": cfg.sysBg || "#22181B",
      "--color-code-bg": cfg.bg,
      "--color-scrollbar-thumb": cfg.border,
      "--color-grid-line": "rgba(255, 255, 255, 0.03)",
    },
  };
}

function makeLightTheme(
  id: string,
  name: string,
  description: string,
  cfg: {
    bg: string;
    sidebar: string;
    panel: string;
    surface: string;
    surface2: string;
    hover: string;
    input: string;
    text: string;
    text2: string;
    muted: string;
    border: string;
    borderSubtle: string;
    accent: string;
    accentHover: string;
    accentMuted: string;
    accentFg?: string;
    success?: string;
    warning?: string;
    danger?: string;
    info?: string;
    sysBg?: string;
  }
): ThemeDefinition {
  return {
    id,
    name,
    category: "light",
    description,
    tokens: {
      "--color-app-background": cfg.bg,
      "--color-sidebar-background": cfg.sidebar,
      "--color-panel-background": cfg.panel,
      "--color-surface": cfg.surface,
      "--color-surface-secondary": cfg.surface2,
      "--color-surface-hover": cfg.hover,
      "--color-input-background": cfg.input,
      "--color-text-primary": cfg.text,
      "--color-text-secondary": cfg.text2,
      "--color-text-muted": cfg.muted,
      "--color-text-inverse": "#FFFFFF",
      "--color-border": cfg.border,
      "--color-border-subtle": cfg.borderSubtle,
      "--color-divider": cfg.borderSubtle,
      "--color-accent": cfg.accent,
      "--color-accent-hover": cfg.accentHover,
      "--color-accent-muted": cfg.accentMuted,
      "--color-accent-foreground": cfg.accentFg || "#FFFFFF",
      "--color-success": cfg.success || "#0E8A62",
      "--color-warning": cfg.warning || "#B4690E",
      "--color-danger": cfg.danger || "#D03A24",
      "--color-info": cfg.info || "#5B44D6",
      "--color-user-message-bg": cfg.surface,
      "--color-assistant-message-bg": cfg.surface,
      "--color-system-message-bg": cfg.sysBg || "#FDF0EE",
      "--color-code-bg": cfg.surface2,
      "--color-scrollbar-thumb": cfg.border,
      "--color-grid-line": "rgba(16, 19, 25, 0.04)",
    },
  };
}

export const THEME_REGISTRY: ThemeDefinition[] = [
  // ── 10 DARK THEMES ────────────────────────────────────────────────────────
  makeDarkTheme(
    "openroot-dark",
    "Openroot Dark",
    "Default Only Mehek dark ink console with Openroot Blue and Mint.",
    {
      bg: "#101319",
      sidebar: "#101319",
      panel: "#151A23",
      surface: "#151A23",
      surface2: "#1C222E",
      hover: "#252D3D",
      input: "#101319",
      text: "#FFFFFF",
      text2: "#D8E0EB",
      muted: "#9AA7B8",
      border: "rgba(255, 255, 255, 0.24)",
      borderSubtle: "rgba(255, 255, 255, 0.12)",
      accent: "#4169E1",
      accentHover: "#3457C5",
      accentMuted: "rgba(65, 105, 225, 0.16)",
    }
  ),
  makeDarkTheme(
    "midnight-blue",
    "Midnight Blue",
    "Deep navy backdrop with muted slate-blue surfaces and cool blue accent.",
    {
      bg: "#0A101F",
      sidebar: "#0B1324",
      panel: "#111C33",
      surface: "#111C33",
      surface2: "#172542",
      hover: "#1F3259",
      input: "#0A101F",
      text: "#F2F6FF",
      text2: "#C7D6F0",
      muted: "#8BA2C9",
      border: "rgba(148, 180, 255, 0.25)",
      borderSubtle: "rgba(148, 180, 255, 0.13)",
      accent: "#3B82F6",
      accentHover: "#2563EB",
      accentMuted: "rgba(59, 130, 246, 0.18)",
    }
  ),
  makeDarkTheme(
    "graphite",
    "Graphite",
    "Neutral charcoal and slate-grey surfaces for a minimal professional console.",
    {
      bg: "#16171A",
      sidebar: "#191B1F",
      panel: "#202227",
      surface: "#202227",
      surface2: "#292C33",
      hover: "#343842",
      input: "#16171A",
      text: "#F4F5F7",
      text2: "#D0D4DC",
      muted: "#969CA8",
      border: "rgba(255, 255, 255, 0.2)",
      borderSubtle: "rgba(255, 255, 255, 0.1)",
      accent: "#5C7CFA",
      accentHover: "#4C6EF5",
      accentMuted: "rgba(92, 124, 250, 0.16)",
    }
  ),
  makeDarkTheme(
    "oled-black",
    "OLED Black",
    "True black primary background with crisp elevated grey borders.",
    {
      bg: "#000000",
      sidebar: "#050507",
      panel: "#0D0E12",
      surface: "#0D0E12",
      surface2: "#16181F",
      hover: "#20232D",
      input: "#000000",
      text: "#FFFFFF",
      text2: "#D6DCE6",
      muted: "#8E97A6",
      border: "rgba(255, 255, 255, 0.24)",
      borderSubtle: "rgba(255, 255, 255, 0.12)",
      accent: "#4169E1",
      accentHover: "#3457C5",
      accentMuted: "rgba(65, 105, 225, 0.18)",
    }
  ),
  makeDarkTheme(
    "nord-frost",
    "Nord Frost",
    "Cool Nordic blue-grey palette with crisp icy cyan accents.",
    {
      bg: "#242933",
      sidebar: "#282E3A",
      panel: "#2E3440",
      surface: "#2E3440",
      surface2: "#3B4252",
      hover: "#434C5E",
      input: "#242933",
      text: "#ECEFF4",
      text2: "#D8DEE9",
      muted: "#A3B1C6",
      border: "rgba(216, 222, 233, 0.22)",
      borderSubtle: "rgba(216, 222, 233, 0.11)",
      accent: "#5E81AC",
      accentHover: "#4C6F99",
      accentMuted: "rgba(94, 129, 172, 0.22)",
      success: "#8FBCBB",
      info: "#88C0D0",
    }
  ),
  makeDarkTheme(
    "dracula",
    "Dracula",
    "Deep charcoal-purple base with balanced violet and cyan accents.",
    {
      bg: "#1E1F29",
      sidebar: "#21222C",
      panel: "#282A36",
      surface: "#282A36",
      surface2: "#343746",
      hover: "#414558",
      input: "#1E1F29",
      text: "#F8F8F2",
      text2: "#DFDFE8",
      muted: "#9EA8C7",
      border: "rgba(189, 147, 249, 0.28)",
      borderSubtle: "rgba(248, 248, 242, 0.12)",
      accent: "#7C5CFF",
      accentHover: "#6947EB",
      accentMuted: "rgba(124, 92, 255, 0.2)",
      success: "#50FA7B",
      warning: "#F1FA8C",
      danger: "#FF5555",
      info: "#BD93F9",
    }
  ),
  makeDarkTheme(
    "solarized-dark",
    "Solarized Dark",
    "Classic deep blue-green background with warm subdued foregrounds.",
    {
      bg: "#002B36",
      sidebar: "#00242E",
      panel: "#073642",
      surface: "#073642",
      surface2: "#0B4352",
      hover: "#125163",
      input: "#002B36",
      text: "#FDF6E3",
      text2: "#EEE8D5",
      muted: "#93A1A1",
      border: "rgba(147, 161, 161, 0.28)",
      borderSubtle: "rgba(147, 161, 161, 0.14)",
      accent: "#268BD2",
      accentHover: "#1D74B3",
      accentMuted: "rgba(38, 139, 210, 0.2)",
      success: "#2AA198",
      warning: "#B58900",
      danger: "#DC322F",
      info: "#6C71C4",
    }
  ),
  makeDarkTheme(
    "forest-night",
    "Forest Night",
    "Deep green-black backdrop with muted emerald and mint surfaces.",
    {
      bg: "#0B1410",
      sidebar: "#0D1813",
      panel: "#12211A",
      surface: "#12211A",
      surface2: "#182D23",
      hover: "#203B2E",
      input: "#0B1410",
      text: "#F2FAF6",
      text2: "#CDE6D9",
      muted: "#8EB5A1",
      border: "rgba(53, 211, 161, 0.24)",
      borderSubtle: "rgba(53, 211, 161, 0.12)",
      accent: "#1D9E75",
      accentHover: "#168260",
      accentMuted: "rgba(29, 158, 117, 0.2)",
    }
  ),
  makeDarkTheme(
    "warm-charcoal",
    "Warm Charcoal",
    "Dark warm-grey base with subtle sand and amber highlights.",
    {
      bg: "#191715",
      sidebar: "#1D1A17",
      panel: "#24201C",
      surface: "#24201C",
      surface2: "#2E2924",
      hover: "#3B352E",
      input: "#191715",
      text: "#FAF6F0",
      text2: "#E0D7CA",
      muted: "#ACA090",
      border: "rgba(255, 224, 178, 0.22)",
      borderSubtle: "rgba(255, 224, 178, 0.11)",
      accent: "#D97706",
      accentHover: "#B45309",
      accentMuted: "rgba(217, 119, 6, 0.2)",
    }
  ),
  makeDarkTheme(
    "deep-violet",
    "Deep Violet",
    "Dark violet-tinted surfaces with refined lavender accents.",
    {
      bg: "#13101F",
      sidebar: "#161226",
      panel: "#1D1833",
      surface: "#1D1833",
      surface2: "#262042",
      hover: "#322A57",
      input: "#13101F",
      text: "#F7F5FF",
      text2: "#D8D0F5",
      muted: "#A499CE",
      border: "rgba(167, 139, 250, 0.26)",
      borderSubtle: "rgba(167, 139, 250, 0.13)",
      accent: "#7A63F5",
      accentHover: "#644CE0",
      accentMuted: "rgba(122, 99, 245, 0.2)",
    }
  ),

  // ── 8 LIGHT THEMES ────────────────────────────────────────────────────────
  makeLightTheme(
    "openroot-light",
    "Openroot Light",
    "Light counterpart of Openroot Dark with crisp white and Openroot Blue.",
    {
      bg: "#F4F6FA",
      sidebar: "#EAEEF6",
      panel: "#FFFFFF",
      surface: "#FFFFFF",
      surface2: "#E9EEF7",
      hover: "#DCE4F2",
      input: "#FFFFFF",
      text: "#101319",
      text2: "#283244",
      muted: "#526077",
      border: "#CBD5E1",
      borderSubtle: "#E2E8F0",
      accent: "#3158D0",
      accentHover: "#2647B0",
      accentMuted: "rgba(49, 88, 208, 0.12)",
    }
  ),
  makeLightTheme(
    "paper-white",
    "Paper White",
    "Pure clean white surfaces with high-contrast neutral ink typography.",
    {
      bg: "#FFFFFF",
      sidebar: "#F7F7F8",
      panel: "#FAFAFB",
      surface: "#FFFFFF",
      surface2: "#F1F3F5",
      hover: "#E6E9ED",
      input: "#FFFFFF",
      text: "#111827",
      text2: "#374151",
      muted: "#5A6577",
      border: "#D1D5DB",
      borderSubtle: "#E5E7EB",
      accent: "#2563EB",
      accentHover: "#1D4ED8",
      accentMuted: "rgba(37, 99, 235, 0.1)",
    }
  ),
  makeLightTheme(
    "soft-ivory",
    "Soft Ivory",
    "Warm ivory canvas with soft beige secondary panels for comfortable reading.",
    {
      bg: "#FBF8F1",
      sidebar: "#F3EDE0",
      panel: "#FFFDF8",
      surface: "#FFFDF8",
      surface2: "#EFE7D6",
      hover: "#E5DBC5",
      input: "#FFFDF8",
      text: "#1F1B16",
      text2: "#3D352B",
      muted: "#6B5F50",
      border: "#D8CEBC",
      borderSubtle: "#EAE2D3",
      accent: "#2E5AAC",
      accentHover: "#23478A",
      accentMuted: "rgba(46, 90, 172, 0.12)",
    }
  ),
  makeLightTheme(
    "arctic-light",
    "Arctic Light",
    "Cool pale blue-grey surfaces with crisp glacier blue accents.",
    {
      bg: "#EEF4FA",
      sidebar: "#E4EDF6",
      panel: "#F8FBFF",
      surface: "#F8FBFF",
      surface2: "#E1ECF7",
      hover: "#D3E2F2",
      input: "#FFFFFF",
      text: "#0F1E2E",
      text2: "#263B52",
      muted: "#4C647D",
      border: "#C2D4E8",
      borderSubtle: "#DCE7F3",
      accent: "#0284C7",
      accentHover: "#0369A1",
      accentMuted: "rgba(2, 132, 199, 0.12)",
    }
  ),
  makeLightTheme(
    "solarized-light",
    "Solarized Light",
    "Warm pale cream background with subdued dark teal ink typography.",
    {
      bg: "#FDF6E3",
      sidebar: "#F5EEDB",
      panel: "#EEE8D5",
      surface: "#FDF6E3",
      surface2: "#E6DFCB",
      hover: "#DDD5BE",
      input: "#FDF6E3",
      text: "#073642",
      text2: "#1D4D58",
      muted: "#586E75",
      border: "#CEC6B0",
      borderSubtle: "#E4DEC9",
      accent: "#268BD2",
      accentHover: "#1B6CA6",
      accentMuted: "rgba(38, 139, 210, 0.14)",
    }
  ),
  makeLightTheme(
    "mint-canvas",
    "Mint Canvas",
    "Light sage-mint surfaces with refined forest green accents.",
    {
      bg: "#F1FAF6",
      sidebar: "#E5F4ED",
      panel: "#FAFFFD",
      surface: "#FAFFFD",
      surface2: "#DFF1E8",
      hover: "#CFE8DC",
      input: "#FFFFFF",
      text: "#0E241C",
      text2: "#204034",
      muted: "#486B5D",
      border: "#BBD9CB",
      borderSubtle: "#D7ECE2",
      accent: "#0F8A62",
      accentHover: "#0B6E4E",
      accentMuted: "rgba(15, 138, 98, 0.12)",
    }
  ),
  makeLightTheme(
    "lavender-mist",
    "Lavender Mist",
    "Soft light-violet canvas with muted indigo-violet accents.",
    {
      bg: "#F5F3FC",
      sidebar: "#ECE8F8",
      panel: "#FCFBFF",
      surface: "#FCFBFF",
      surface2: "#E7E1F7",
      hover: "#DAD1F3",
      input: "#FFFFFF",
      text: "#18132B",
      text2: "#30284D",
      muted: "#5A507A",
      border: "#CCC3EA",
      borderSubtle: "#E2DCF5",
      accent: "#644CE0",
      accentHover: "#5039C7",
      accentMuted: "rgba(100, 76, 224, 0.12)",
    }
  ),
  makeLightTheme(
    "warm-sand",
    "Warm Sand",
    "Pale sand neutrals with restrained amber and espresso accents.",
    {
      bg: "#F7F2EA",
      sidebar: "#EFE7DB",
      panel: "#FCF9F4",
      surface: "#FCF9F4",
      surface2: "#EAE0D0",
      hover: "#DFD2BE",
      input: "#FCF9F4",
      text: "#241D15",
      text2: "#423628",
      muted: "#6E5D4B",
      border: "#D5C8B6",
      borderSubtle: "#E6DDD0",
      accent: "#B45309",
      accentHover: "#92400E",
      accentMuted: "rgba(180, 83, 9, 0.12)",
    }
  ),
];

export const DEFAULT_DARK_THEME_ID = "openroot-dark";
export const DEFAULT_LIGHT_THEME_ID = "openroot-light";

export function getThemeById(id: string | null | undefined): ThemeDefinition | undefined {
  if (!id) return undefined;
  return THEME_REGISTRY.find((t) => t.id === id);
}

export function getAccentById(id: string | null | undefined): AccentOption | undefined {
  if (!id) return undefined;
  return ACCENT_OPTIONS.find((a) => a.id === id);
}

export function resolveThemeTokens(
  theme: ThemeDefinition,
  accentOverrideId: string | null
): ThemeTokens {
  const accent = getAccentById(accentOverrideId);
  if (!accent) {
    return theme.tokens;
  }
  return {
    ...theme.tokens,
    "--color-accent": accent.hex,
    "--color-accent-hover": accent.hoverHex,
    "--color-accent-muted": accent.mutedHex,
    "--color-accent-foreground": accent.foregroundHex,
  };
}
