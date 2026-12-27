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
    selected_voice: string;
    rate: number;
    volume: number;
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

export interface MehekAPI {
  sendCommand: (command: Record<string, unknown>) => Promise<{ ok: boolean; error?: string }>;
  restartBackend: () => Promise<{ ok: boolean }>;
  onEvent: (callback: (event: Record<string, unknown>) => void) => () => void;
}

declare global {
  interface Window {
    mehekAPI?: MehekAPI;
  }
}
