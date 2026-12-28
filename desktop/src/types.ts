export type InteractionMode = "text" | "voice";

export type VoiceState =
  | "idle"
  | "listening"
  | "processing"
  | "speaking"
  | "error"
  | "microphone_unavailable";

export interface TerminalEntry {
  id: string;
  role: "user" | "assistant" | "system";
  mode: InteractionMode;
  text: string;
  timestamp: string;
  label?: string;
}

export interface TTSVoiceInfo {
  id: string;
  name: string;
  language: string;
  engine: string;
  gender?: string;
  style?: string;
  offline?: boolean;
  supports_english?: boolean;
  supports_bengali?: boolean;
}

export interface VoiceSetupReport {
  hardware: {
    cpu_cores: number;
    total_ram_gb: number;
    available_ram_gb: number;
    has_gpu: boolean;
    gpu_name: string;
    recommended_whisper_model: string;
    device: string;
    compute_type: string;
  };
  microphone_available: boolean;
  microphone_devices: string[];
  whisper_model: string;
  whisper_cached: boolean;
  whisper_cache_path: string;
  tts_capabilities: {
    voices: TTSVoiceInfo[];
    selected_voice_id?: string;
    selected_voice: string;
    bengali_voice_id?: string;
    speed?: number;
    rate: number;
    volume: number;
    enabled?: boolean;
    language?: string;
    auto_language_routing?: boolean;
    english_available: boolean;
    bengali_available: boolean;
    bengali_note: string;
  };
  bengali_tts_evaluation: {
    supported: boolean;
    reason: string;
  };
  status: string;
}

export interface GroqPoolModelInfo {
  model_id: string;
  display_name: string;
  eligible: boolean;
  block_reason: string;
  rpm_used: number;
  rpd_used: number;
  rpd_soft_limit: number;
  remaining_requests: number;
  tokens_used_estimated: number;
  cooldown_seconds: number;
}

export interface GroqPoolStatus {
  active_model: string;
  available_models: string[];
  unavailable_models: string[];
  last_switch_event: string;
  models: GroqPoolModelInfo[];
}

export type OperatingMode = "internet" | "private" | "adaptive";

export interface OperatingModeStatus {
  mode: OperatingMode;
  allowed_providers: string[];
  blocked_providers: string[];
  execution_priority: string[];
}

export interface OllamaStatus {
  ollama_installed: boolean;
  service_running: boolean;
  base_url?: string;
  installed_models: string[];
  selected_model: string;
  qwen_available: boolean;
}

export interface SettingsSnapshot {
  ai_providers?: {
    operating_mode?: OperatingModeStatus;
    ollama?: OllamaStatus;
    priority: string[];
    oblique: { active: boolean; discovered_apps: number };
    groq: {
      enabled: boolean;
      available: boolean;
      model: string;
      free_tier_only: boolean;
      usage: Record<string, unknown>;
    };
    groq_pool?: GroqPoolStatus;
    gemini: {
      enabled: boolean;
      available: boolean;
      model: string;
      usage: Record<string, unknown>;
    };
  };
  browser?: {
    profiles: Array<{ display_name: string; directory: string; alias: string }>;
    default_profile: string;
  };
  automation?: {
    destructive_confirmation: boolean;
    arbitrary_shell_blocked: boolean;
    discovered_apps: number;
    workflows: string[];
  };
  memory?: {
    kpis: Record<string, unknown>;
    workflows_count: number;
  };
  privacy?: {
    raw_transcripts_stored: boolean;
    audio_retained: boolean;
    credentials_protected: boolean;
  };
  stt?: Record<string, unknown>;
}

export interface MehekAppInfo {
  productName: string;
  company: string;
  appVersion: string;
  electronVersion: string;
  chromeVersion: string;
  nodeVersion: string;
  platform: string;
  arch: string;
}

export interface MehekAPI {
  sendCommand: (command: Record<string, unknown>) => Promise<{ ok: boolean; error?: string }>;
  restartBackend: () => Promise<{ ok: boolean }>;
  windowAction?: (action: string) => Promise<{ ok: boolean; zoom?: number; fullscreen?: boolean; maximized?: boolean }>;
  getAppInfo?: () => Promise<MehekAppInfo>;
  onEvent: (callback: (event: Record<string, unknown>) => void) => () => void;
}

declare global {
  interface Window {
    mehekAPI?: MehekAPI;
  }
}
