import React, { useEffect, useState } from "react";
import {
  Brain,
  Cpu,
  Globe,
  Info,
  Mic,
  Palette,
  Shield,
  Sliders,
  Terminal,
  Volume2,
  VolumeX,
  Wrench,
  X,
} from "lucide-react";
import { AppearanceSettings } from "./AppearanceSettings";
import type {
  InteractionMode,
  MehekAppInfo,
  SettingsSnapshot,
  TTSVoiceInfo,
  VoiceSetupReport,
  VoiceState,
} from "../types";
import mehekIcon from "../../assets/branding/only-mehek-original.png";

export type SettingsSectionId =
  | "general"
  | "appearance"
  | "application_controls"
  | "voice_speech"
  | "ai_providers"
  | "browser_profiles"
  | "automation_permissions"
  | "memory_personalization"
  | "privacy_data"
  | "about_updates";

interface SettingsSectionDef {
  id: SettingsSectionId;
  title: string;
  description: string;
  icon: React.ReactNode;
}

export const SETTINGS_SECTIONS: SettingsSectionDef[] = [
  {
    id: "general",
    title: "GENERAL",
    description: "User profile label, default interaction mode, and workspace preferences.",
    icon: <Sliders size={14} />,
  },
  {
    id: "appearance",
    title: "APPEARANCE",
    description: "Appearance mode, 18-theme Dark & Light gallery, accent colour, and live preview.",
    icon: <Palette size={14} />,
  },
  {
    id: "application_controls",
    title: "APPLICATION CONTROLS",
    description: "Session, editing, display zoom, window controls, and application exit.",
    icon: <Terminal size={14} />,
  },
  {
    id: "voice_speech",
    title: "VOICE & SPEECH",
    description: "Centralized speech recognition, microphone, feminine voice selection, and setup.",
    icon: <Mic size={14} />,
  },
  {
    id: "ai_providers",
    title: "AI & PROVIDERS",
    description: "Oblique AI, Groq, and Google Gemini priority, models, and sanitized usage.",
    icon: <Cpu size={14} />,
  },
  {
    id: "browser_profiles",
    title: "BROWSER & PROFILES",
    description: "Chrome profile discovery, aliases, and session defaults.",
    icon: <Globe size={14} />,
  },
  {
    id: "automation_permissions",
    title: "AUTOMATION & PERMISSIONS",
    description: "Safety gates, confirmation rules, and discovered application controls.",
    icon: <Wrench size={14} />,
  },
  {
    id: "memory_personalization",
    title: "MEMORY & PERSONALIZATION",
    description: "Behavioural capture KPIs, episodic memory, and saved workflows.",
    icon: <Brain size={14} />,
  },
  {
    id: "privacy_data",
    title: "PRIVACY & DATA",
    description: "Retention controls, credential protection, and conversation export.",
    icon: <Shield size={14} />,
  },
  {
    id: "about_updates",
    title: "ABOUT & UPDATES",
    description: "Product identity, version metadata, and runtime environment.",
    icon: <Info size={14} />,
  },
];

interface SettingsCentreProps {
  initialSection?: SettingsSectionId;
  userLabel: string;
  mode: InteractionMode;
  showMonitor: boolean;
  onToggleMonitor: () => void;
  onSwitchMode: (mode: InteractionMode) => void;
  onClearConversation: () => void;
  onExportConversation: () => void;
  onClose: () => void;
  sendCommand: (cmd: Record<string, unknown>) => void;
  // Voice & Speech state
  language: string;
  onChangeLanguage: (lang: string) => void;
  ttsEnabled: boolean;
  onChangeTtsEnabled: (enabled: boolean) => void;
  voices: TTSVoiceInfo[];
  selectedVoiceId: string;
  selectedVoice: string;
  onSelectVoice: (voice: TTSVoiceInfo) => void;
  speechSpeed: number;
  onChangeSpeechSpeed: (speed: number) => void;
  speechVolume: number;
  onChangeSpeechVolume: (volume: number) => void;
  autoLangRouting: boolean;
  onChangeAutoLangRouting: (val: boolean) => void;
  bengaliNote: string;
  voiceState: VoiceState;
  muted: boolean;
  setupReport: VoiceSetupReport | null;
  setupProgress: { message: string; percent: number } | null;
  snapshot: SettingsSnapshot | null;
}

export function SettingsCentre(props: SettingsCentreProps) {
  const [activeSection, setActiveSection] = useState<SettingsSectionId>(
    props.initialSection || "general"
  );
  const [draftUserLabel, setDraftUserLabel] = useState<string>(props.userLabel);
  const [savedNotice, setSavedNotice] = useState<string>("");
  const [appInfo, setAppInfo] = useState<MehekAppInfo | null>(null);

  useEffect(() => {
    setDraftUserLabel(props.userLabel);
  }, [props.userLabel]);

  useEffect(() => {
    if (window.mehekAPI?.getAppInfo) {
      void window.mehekAPI.getAppInfo().then(setAppInfo);
    }
  }, []);

  const flashSaved = (msg: string) => {
    setSavedNotice(msg);
    setTimeout(() => setSavedNotice(""), 2000);
  };

  const currentMeta =
    SETTINGS_SECTIONS.find((s) => s.id === activeSection) || SETTINGS_SECTIONS[0];

  const runWindowAction = (action: string) => {
    void window.mehekAPI?.windowAction?.(action);
  };

  const applyVoiceSettings = () => {
    props.sendCommand({
      type: "tts_config",
      voice_id: props.selectedVoiceId,
      voice_name: props.selectedVoice,
      speed: props.speechSpeed,
      volume: props.speechVolume,
      enabled: props.ttsEnabled,
      language: props.language,
      auto_language_routing: props.autoLangRouting,
    });
    props.sendCommand({ type: "language_set", language: props.language });
    flashSaved("Voice & speech settings saved.");
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-label="Only Mehek Settings Centre" data-testid="settings-centre">
      <div className="settings-shell">
        <aside className="settings-sidebar" aria-label="Settings Categories">
          <div className="settings-sidebar-header">
            <img src={mehekIcon} alt="Only Mehek" className="brand-logo" />
            <div>
              <div className="settings-brand-title">SETTINGS</div>
              <div className="settings-brand-sub">CONFIGURATION CENTRE</div>
            </div>
          </div>

          <nav className="settings-nav">
            {SETTINGS_SECTIONS.map((sec) => (
              <button
                key={sec.id}
                type="button"
                className={`settings-nav-btn ${activeSection === sec.id ? "active" : ""}`}
                onClick={() => {
                  setActiveSection(sec.id);
                  if (sec.id === "voice_speech" && !props.setupReport) {
                    props.sendCommand({ type: "setup_inspect" });
                  }
                }}
              >
                {sec.icon}
                <span>{sec.title}</span>
              </button>
            ))}
          </nav>
        </aside>

        <div className="settings-main">
          <header className="settings-main-header">
            <div>
              <h2 className="settings-section-title">{currentMeta.title}</h2>
              <p className="settings-section-desc">{currentMeta.description}</p>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
              {savedNotice && <span className="settings-saved-tag">{savedNotice}</span>}
              <button type="button" className="secondary-btn" onClick={props.onClose} aria-label="Close Settings">
                <X size={14} /> Close
              </button>
            </div>
          </header>

          <div className="settings-content">
            {activeSection === "general" && (
              <div className="settings-group">
                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">USER &amp; SESSION PREFERENCES</div>
                  <div className="field-group">
                    <label>User Display Name</label>
                    <div style={{ display: "flex", gap: "8px" }}>
                      <input
                        type="text"
                        value={draftUserLabel}
                        onChange={(e) => setDraftUserLabel(e.target.value)}
                      />
                      <button
                        type="button"
                        className="primary-btn"
                        onClick={() => {
                          props.sendCommand({ type: "settings_update", user_label: draftUserLabel });
                          flashSaved("Display name updated.");
                        }}
                      >
                        Apply
                      </button>
                    </div>
                  </div>
                  <div className="field-group">
                    <label>Default Interaction Mode</label>
                    <div style={{ display: "flex", gap: "8px" }}>
                      <button
                        type="button"
                        className={props.mode === "text" ? "primary-btn" : "secondary-btn"}
                        onClick={() => props.onSwitchMode("text")}
                      >
                        Text Mode
                      </button>
                      <button
                        type="button"
                        className={props.mode === "voice" ? "primary-btn" : "secondary-btn"}
                        onClick={() => props.onSwitchMode("voice")}
                      >
                        Voice Mode
                      </button>
                    </div>
                  </div>
                  <div className="field-group">
                    <label>
                      <input
                        type="checkbox"
                        checked={props.showMonitor}
                        onChange={props.onToggleMonitor}
                      />{" "}
                      Show System Intelligence Monitor Panel
                    </label>
                  </div>
                </div>
              </div>
            )}

            {activeSection === "appearance" && <AppearanceSettings />}

            {activeSection === "application_controls" && (
              <div className="settings-group">
                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">A. FILE &amp; SESSION</div>
                  <div className="controls-row">
                    <button type="button" className="secondary-btn" onClick={() => { props.onClearConversation(); flashSaved("Conversation cleared."); }}>
                      Clear Conversation (Ctrl+L)
                    </button>
                    <button type="button" className="secondary-btn" onClick={() => { props.onExportConversation(); flashSaved("Conversation exported."); }}>
                      Export Conversation
                    </button>
                    <button type="button" className="icon-btn danger" onClick={() => runWindowAction("exit")}>
                      Exit Only Mehek
                    </button>
                  </div>
                </div>

                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">B. EDITING</div>
                  <div className="controls-row">
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("edit_undo")}>Undo (Ctrl+Z)</button>
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("edit_redo")}>Redo (Ctrl+Y)</button>
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("edit_cut")}>Cut (Ctrl+X)</button>
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("edit_copy")}>Copy (Ctrl+C)</button>
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("edit_paste")}>Paste (Ctrl+V)</button>
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("edit_select_all")}>Select All (Ctrl+A)</button>
                  </div>
                </div>

                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">C. VIEW &amp; DISPLAY</div>
                  <div className="controls-row">
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("zoom_in")}>Zoom In</button>
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("zoom_out")}>Zoom Out</button>
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("zoom_reset")}>Reset Zoom</button>
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("toggle_fullscreen")}>Toggle Full Screen</button>
                  </div>
                </div>

                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">D. WINDOW MANAGEMENT</div>
                  <div className="controls-row">
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("minimize")}>Minimize</button>
                    <button type="button" className="secondary-btn" onClick={() => runWindowAction("maximize_restore")}>Maximize / Restore</button>
                  </div>
                </div>

                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">E. HELP &amp; INFORMATION</div>
                  <div className="controls-row">
                    <button type="button" className="secondary-btn" onClick={() => { props.sendCommand({ type: "get_state" }); flashSaved("Diagnostics refreshed."); }}>
                      Refresh Diagnostics
                    </button>
                    <button type="button" className="secondary-btn" onClick={() => setActiveSection("about_updates")}>
                      About Only Mehek
                    </button>
                  </div>
                </div>
              </div>
            )}

            {activeSection === "voice_speech" && (
              <div className="settings-group">
                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">A. SPEECH RECOGNITION &amp; B. MICROPHONE</div>
                  <div className="field-group">
                    <label>Recognition Language (Offline Faster-Whisper)</label>
                    <select value={props.language} onChange={(e) => props.onChangeLanguage(e.target.value)}>
                      <option value="en">English (en)</option>
                      <option value="bn">Bengali (bn — offline multilingual)</option>
                      <option value="auto">Auto-detect</option>
                    </select>
                  </div>
                  <div className="kv-list">
                    <div className="kv-row"><span>Voice Subsystem State</span><strong>{props.voiceState.toUpperCase()}</strong></div>
                    <div className="kv-row"><span>Microphone Status</span><strong>{props.muted ? "MUTED" : "ACTIVE / READY"}</strong></div>
                    <div className="kv-row">
                      <span>Detected Microphones</span>
                      <strong>
                        {props.setupReport
                          ? props.setupReport.microphone_available
                            ? `${props.setupReport.microphone_devices.length} device(s)`
                            : "Unavailable"
                          : "Click Inspect Hardware below"}
                      </strong>
                    </div>
                  </div>
                </div>

                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">C. SPEECH OUTPUT &amp; D. VOICE PERSONALITY</div>
                  <div className="field-group">
                    <label>
                      <input type="checkbox" checked={props.ttsEnabled} onChange={(e) => props.onChangeTtsEnabled(e.target.checked)} />{" "}
                      Enable Spoken Output (Offline TTS)
                    </label>
                    <label>
                      <input type="checkbox" checked={props.autoLangRouting} onChange={(e) => props.onChangeAutoLangRouting(e.target.checked)} />{" "}
                      Automatic Language-Aware Voice Routing (English / Bengali)
                    </label>
                  </div>

                  <div className="voice-personality-section">
                    <div className="voice-section-header">
                      <span>VOICE &amp; PERSONALITY</span>
                      <span className="voice-active-label">ACTIVE: {props.selectedVoice || "Default Female"}</span>
                    </div>
                    <div className="voice-list">
                      {props.voices.map((v) => {
                        const isActive = v.id === props.selectedVoiceId || v.name === props.selectedVoice;
                        return (
                          <div key={v.id} className={`voice-item ${isActive ? "active" : ""}`}>
                            <div className="voice-item-info">
                              <div className="voice-item-name">{v.name}</div>
                              <div className="voice-item-meta">
                                {v.style || "Assistant Voice"} · {v.gender || "Unverified"} · {v.language} ·{" "}
                                {v.engine.toUpperCase()} · {v.offline === false ? "ONLINE" : "OFFLINE"}
                              </div>
                            </div>
                            <div className="voice-item-actions">
                              <button
                                type="button"
                                className="secondary-btn"
                                onClick={() =>
                                  props.sendCommand({
                                    type: "tts_preview",
                                    voice_id: v.id,
                                    text: "Hello Somu, I am Mehek. How can I help you today?",
                                  })
                                }
                              >
                                Preview
                              </button>
                              <button
                                type="button"
                                className={isActive ? "icon-btn mint" : "primary-btn"}
                                onClick={() => props.onSelectVoice(v)}
                              >
                                {isActive ? "Selected" : "Select"}
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  <div className="field-group">
                    <label>Speech Speed: {props.speechSpeed.toFixed(1)}x</label>
                    <input type="range" min="0.6" max="1.8" step="0.1" value={props.speechSpeed} onChange={(e) => props.onChangeSpeechSpeed(Number(e.target.value))} />
                  </div>
                  <div className="field-group">
                    <label>Speech Volume: {props.speechVolume}%</label>
                    <input type="range" min="0" max="100" step="5" value={props.speechVolume} onChange={(e) => props.onChangeSpeechVolume(Number(e.target.value))} />
                  </div>
                  {props.bengaliNote && <p className="settings-note">{props.bengaliNote}</p>}

                  <div className="controls-row">
                    <button type="button" className="primary-btn" onClick={applyVoiceSettings}>Save Voice Settings</button>
                    <button type="button" className="secondary-btn" onClick={() => props.sendCommand({ type: "tts_test" })}>
                      <Volume2 size={14} /> Test English Speech
                    </button>
                    <button type="button" className="icon-btn danger" onClick={() => props.sendCommand({ type: "tts_stop" })}>
                      <VolumeX size={14} /> Stop Speaking
                    </button>
                  </div>
                </div>

                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">E. VOICE SETUP &amp; DIAGNOSTICS</div>
                  {props.setupProgress && (
                    <div className="settings-note" style={{ color: "var(--mehek-yellow)" }}>
                      {props.setupProgress.message} ({props.setupProgress.percent}%)
                    </div>
                  )}
                  {props.setupReport ? (
                    <div className="kv-list">
                      <div className="kv-row">
                        <span>Hardware</span>
                        <strong>{props.setupReport.hardware.cpu_cores} cores · {props.setupReport.hardware.total_ram_gb} GB RAM</strong>
                      </div>
                      <div className="kv-row">
                        <span>Whisper Model</span>
                        <strong>{props.setupReport.whisper_model} ({props.setupReport.whisper_cached ? "Cached" : "Not cached"})</strong>
                      </div>
                      <div className="kv-row">
                        <span>Bengali Offline TTS</span>
                        <strong>{props.setupReport.bengali_tts_evaluation.supported ? "Available" : props.setupReport.bengali_tts_evaluation.reason}</strong>
                      </div>
                    </div>
                  ) : (
                    <div className="settings-note">Run hardware inspection to check local Whisper and TTS readiness.</div>
                  )}
                  <div className="controls-row" style={{ marginTop: "10px" }}>
                    <button type="button" className="secondary-btn" onClick={() => props.sendCommand({ type: "setup_inspect" })}>
                      Inspect Hardware
                    </button>
                    <button type="button" className="primary-btn" onClick={() => props.sendCommand({ type: "setup_run" })}>
                      Run Automated Voice Setup
                    </button>
                  </div>
                </div>
              </div>
            )}

            {activeSection === "ai_providers" && (
              <div className="settings-group">
                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">OPERATING MODE</div>
                  <div className="op-mode-grid">
                    {(
                      [
                        {
                          id: "internet",
                          title: "INTERNET MODE",
                          subtitle: "Cloud-Powered Intelligence",
                          desc: "Use Oblique AI, Groq Multi-Model Pool and Google Gemini.",
                          exec: "Oblique AI → Groq → Gemini",
                          extra: "Local LLM: Disabled.",
                        },
                        {
                          id: "private",
                          title: "PRIVATE MODE",
                          subtitle: "On-Device Intelligence",
                          desc: "Use Oblique AI and your installed local Qwen model through Ollama.",
                          exec: "Oblique AI → Ollama / Qwen",
                          extra:
                            "External AI APIs: Completely disabled. AI processing remains on your device. Only Mehek will not send requests to external AI providers while Private Mode is active.",
                        },
                        {
                          id: "adaptive",
                          title: "ADAPTIVE MODE",
                          subtitle: "Hybrid Intelligence",
                          desc: "Use Oblique AI first, Cloud AI when needed, and Local AI as the final fallback.",
                          exec: "Oblique AI → Groq → Gemini → Ollama/Qwen",
                          extra: "Cloud and Local AI: Available according to fallback policy.",
                        },
                      ] as const
                    ).map((item) => {
                      const activeMode = props.snapshot?.ai_providers?.operating_mode?.mode || "adaptive";
                      const isSelected = activeMode === item.id;
                      return (
                        <button
                          key={item.id}
                          type="button"
                          className={`op-mode-card ${isSelected ? "active" : ""}`}
                          onClick={() => {
                            props.sendCommand({ type: "set_operating_mode", mode: item.id });
                            flashSaved(`Switched to ${item.title}.`);
                          }}
                        >
                          <div className="op-mode-card-head">
                            <strong>{item.title}</strong>
                            <span className="op-mode-badge">{isSelected ? "ACTIVE" : "SELECT"}</span>
                          </div>
                          <div className="op-mode-sub">{item.subtitle}</div>
                          <div className="op-mode-desc">{item.desc}</div>
                          <div className="op-mode-exec">Execution: {item.exec}</div>
                          <div className="op-mode-extra">{item.extra}</div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">PROVIDER EXECUTION PRIORITY &amp; LOCAL OLLAMA</div>
                  <div className="kv-list">
                    <div className="kv-row">
                      <span>Allowed Providers</span>
                      <strong>{(props.snapshot?.ai_providers?.operating_mode?.allowed_providers || ["oblique_ai", "groq", "gemini", "ollama"]).join(" → ")}</strong>
                    </div>
                    <div className="kv-row">
                      <span>Blocked Providers</span>
                      <strong>
                        {(props.snapshot?.ai_providers?.operating_mode?.blocked_providers || []).length > 0
                          ? props.snapshot?.ai_providers?.operating_mode?.blocked_providers.join(", ")
                          : "None"}
                      </strong>
                    </div>
                    <div className="kv-row">
                      <span>Local Ollama / Qwen</span>
                      <strong>
                        {props.snapshot?.ai_providers?.ollama?.qwen_available
                          ? `Available (${props.snapshot.ai_providers.ollama.selected_model})`
                          : props.snapshot?.ai_providers?.ollama?.service_running
                            ? "Service running (no Qwen tag found)"
                            : "Offline / Not running"}
                      </strong>
                    </div>
                  </div>
                </div>
                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">A. OBLIQUE AI · B. GROQ · C. GEMINI</div>
                  <div className="kv-list">
                    <div className="kv-row">
                      <span>Oblique AI (Local Intelligence)</span>
                      <strong>ACTIVE · {props.snapshot?.ai_providers?.oblique.discovered_apps ?? 0} apps cataloged</strong>
                    </div>
                    <div className="kv-row">
                      <span>Groq Cloud</span>
                      <strong>
                        {props.snapshot?.ai_providers?.groq.available ? "AVAILABLE" : "UNAVAILABLE"} ·{" "}
                        {props.snapshot?.ai_providers?.groq.model || "configured via .env"}
                      </strong>
                    </div>
                    <div className="kv-row">
                      <span>Google Gemini Cloud</span>
                      <strong>
                        {props.snapshot?.ai_providers?.gemini.available ? "AVAILABLE" : "UNAVAILABLE"} ·{" "}
                        {props.snapshot?.ai_providers?.gemini.model || "configured via .env"}
                      </strong>
                    </div>
                    <div className="kv-row">
                      <span>API Credentials</span>
                      <strong>Protected in .env (never displayed)</strong>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {activeSection === "browser_profiles" && (
              <div className="settings-group">
                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">DETECTED CHROME PROFILES (NON-SENSITIVE METADATA)</div>
                  <div className="kv-list">
                    {(props.snapshot?.browser?.profiles || []).length === 0 ? (
                      <div className="settings-note">No Chrome profiles reported yet. Click Refresh Diagnostics in Application Controls.</div>
                    ) : (
                      (props.snapshot?.browser?.profiles || []).map((p) => (
                        <div key={p.directory} className="kv-row">
                          <span>{p.display_name} ({p.directory})</span>
                          <button
                            type="button"
                            className={props.snapshot?.browser?.default_profile === p.directory ? "icon-btn mint" : "secondary-btn"}
                            onClick={() => {
                              props.sendCommand({ type: "settings_update", default_profile: p.directory });
                              flashSaved(`Default Chrome profile set to ${p.display_name}.`);
                            }}
                          >
                            {props.snapshot?.browser?.default_profile === p.directory ? "Session Default" : "Set Session Default"}
                          </button>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </div>
            )}

            {activeSection === "automation_permissions" && (
              <div className="settings-group">
                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">SAFETY &amp; EXECUTION GATES</div>
                  <div className="kv-list">
                    <div className="kv-row"><span>Destructive Action Confirmation</span><strong>ENFORCED</strong></div>
                    <div className="kv-row"><span>Arbitrary AI Shell Execution</span><strong>BLOCKED</strong></div>
                    <div className="kv-row"><span>Discovered Windows Applications</span><strong>{props.snapshot?.automation?.discovered_apps ?? 0}</strong></div>
                    <div className="kv-row"><span>Registered Workflows</span><strong>{(props.snapshot?.automation?.workflows || []).length}</strong></div>
                  </div>
                </div>
              </div>
            )}

            {activeSection === "memory_personalization" && (
              <div className="settings-group">
                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">OBLIQUE AI LEARNING &amp; BEHAVIOURAL ANALYTICS</div>
                  <div className="kv-list">
                    <div className="kv-row"><span>Behavioural Capture</span><strong>ACTIVE</strong></div>
                    <div className="kv-row"><span>Episodic &amp; Skill Memory</span><strong>ACTIVE</strong></div>
                    <div className="kv-row">
                      <span>Recorded Interactions</span>
                      <strong>{String(props.snapshot?.memory?.kpis?.total_interactions ?? "—")}</strong>
                    </div>
                    <div className="kv-row">
                      <span>Saved Workflows</span>
                      <strong>{props.snapshot?.memory?.workflows_count ?? 0}</strong>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {activeSection === "privacy_data" && (
              <div className="settings-group">
                <div className="settings-subgroup">
                  <div className="settings-subgroup-title">DATA RETENTION &amp; CREDENTIAL PROTECTION</div>
                  <div className="kv-list">
                    <div className="kv-row"><span>Raw Transcript Storage</span><strong>{props.snapshot?.privacy?.raw_transcripts_stored ? "ENABLED" : "DISABLED BY DEFAULT"}</strong></div>
                    <div className="kv-row"><span>Permanent Microphone Audio Recording</span><strong>{props.snapshot?.privacy?.audio_retained ? "ENABLED" : "DISABLED"}</strong></div>
                    <div className="kv-row"><span>API Key &amp; Cookie Protection</span><strong>ENFORCED</strong></div>
                  </div>
                  <div className="controls-row" style={{ marginTop: "12px" }}>
                    <button type="button" className="secondary-btn" onClick={() => { props.onExportConversation(); flashSaved("Conversation exported."); }}>
                      Export Current Conversation
                    </button>
                    <button type="button" className="icon-btn danger" onClick={() => { props.onClearConversation(); flashSaved("Terminal history cleared."); }}>
                      Clear Current Terminal Output
                    </button>
                  </div>
                </div>
              </div>
            )}

            {activeSection === "about_updates" && (
              <div className="settings-group">
                <div className="settings-subgroup">
                  <div className="about-card" style={{ marginTop: 0 }}>
                    <img src={mehekIcon} alt="Only Mehek" className="brand-logo-lg" />
                    <div style={{ fontSize: "13px", lineHeight: 1.5 }}>
                      <div><strong>{appInfo?.productName || "Only Mehek"}</strong></div>
                      <div>Version {appInfo?.appVersion || "1.0.0"}</div>
                      <div style={{ color: "var(--mehek-muted)" }}>Publisher: {appInfo?.company || "Openroot Systems"}</div>
                    </div>
                  </div>
                  <div className="kv-list" style={{ marginTop: "12px" }}>
                    <div className="kv-row"><span>Electron</span><strong>{appInfo?.electronVersion || "Desktop Shell"}</strong></div>
                    <div className="kv-row"><span>Chromium</span><strong>{appInfo?.chromeVersion || "Embedded"}</strong></div>
                    <div className="kv-row"><span>Platform</span><strong>{appInfo ? `${appInfo.platform} (${appInfo.arch})` : "Windows"}</strong></div>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
