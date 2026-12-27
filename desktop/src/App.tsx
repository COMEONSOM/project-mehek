import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  Copy,
  Mic,
  MicOff,
  Radio,
  RotateCcw,
  Send,
  Settings,
  Square,
  Volume2,
  VolumeX,
  Wrench,
} from "lucide-react";
import type {
  InteractionMode,
  TTSVoiceInfo,
  TerminalEntry,
  VoiceSetupReport,
  VoiceState,
} from "./types";
import mehekIcon from "../assets/branding/only-mehek-original.png";

const MODE_STORAGE_KEY = "mehek_interaction_mode";

function formatNow(): string {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function App() {
  const [mode, setMode] = useState<InteractionMode>(() => {
    const saved = window.localStorage.getItem(MODE_STORAGE_KEY);
    return saved === "voice" ? "voice" : "text";
  });

  const [entries, setEntries] = useState<TerminalEntry[]>([]);
  const [userLabel, setUserLabel] = useState<string>("somu");
  const [backendStatus, setBackendStatus] = useState<"starting" | "ready" | "crashed" | "error">(
    "starting"
  );
  const [execStatus, setExecStatus] = useState<string>("idle");
  const [providerStatus, setProviderStatus] = useState<{
    provider: string;
    state: string;
    message: string;
  } | null>(null);
  const [voiceState, setVoiceState] = useState<VoiceState>("idle");
  const [voiceDetail, setVoiceDetail] = useState<string>("");
  const [audioLevel, setAudioLevel] = useState<number>(0);
  const [muted, setMuted] = useState<boolean>(false);
  const [ttsEnabled, setTtsEnabled] = useState<boolean>(true);
  const [language, setLanguage] = useState<string>("en");

  // Text Mode input & history
  const [inputText, setInputText] = useState<string>("");
  const [cmdHistory, setCmdHistory] = useState<string[]>([]);
  const [historyIdx, setHistoryIdx] = useState<number>(-1);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Settings & Setup Wizard
  const [showSettings, setShowSettings] = useState<boolean>(false);
  const [showWizard, setShowWizard] = useState<boolean>(false);
  const [voices, setVoices] = useState<TTSVoiceInfo[]>([]);
  const [selectedVoice, setSelectedVoice] = useState<string>("");
  const [speechSpeed, setSpeechSpeed] = useState<number>(1.0);
  const [speechVolume, setSpeechVolume] = useState<number>(100);
  const [bengaliNote, setBengaliNote] = useState<string>("");
  const [setupReport, setSetupReport] = useState<VoiceSetupReport | null>(null);
  const [setupProgress, setSetupProgress] = useState<{ message: string; percent: number } | null>(
    null
  );

  const terminalEndRef = useRef<HTMLDivElement | null>(null);
  const lastTranscriptRef = useRef<{ text: string; ts: number }>({ text: "", ts: 0 });
  const pendingQueueRef = useRef<Record<string, unknown>[]>([]);
  const processedIdsRef = useRef<Set<string>>(new Set());
  const reqCounterRef = useRef<number>(0);

  const appendEntry = useCallback(
    (role: TerminalEntry["role"], text: string, entryMode: InteractionMode, label?: string) => {
      setEntries((prev) => [
        ...prev,
        {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          role,
          mode: entryMode,
          text,
          timestamp: formatNow(),
          label,
        },
      ]);
    },
    []
  );

  const sendCommand = useCallback((cmd: Record<string, unknown>) => {
    if (window.mehekAPI) {
      void window.mehekAPI.sendCommand(cmd);
    }
  }, []);

  const flushPendingCommands = useCallback(() => {
    while (pendingQueueRef.current.length > 0) {
      const queued = pendingQueueRef.current.shift();
      if (queued) {
        sendCommand(queued);
      }
    }
  }, [sendCommand]);

  useEffect(() => {
    window.localStorage.setItem(MODE_STORAGE_KEY, mode);
  }, [mode]);

  useEffect(() => {
    terminalEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [entries]);

  useEffect(() => {
    const handleGlobalKeys = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.key.toLowerCase() === "l") {
        e.preventDefault();
        setEntries([]);
      }
    };
    window.addEventListener("keydown", handleGlobalKeys);
    return () => window.removeEventListener("keydown", handleGlobalKeys);
  }, []);

  useEffect(() => {
    if (!window.mehekAPI) {
      return;
    }

    const unsubscribe = window.mehekAPI.onEvent((event) => {
      const type = String(event.type || "");
      if (type === "ready") {
        setBackendStatus("ready");
        sendCommand({ type: "get_state" });
        flushPendingCommands();
      } else if (type === "backend_status") {
        const st = String(event.status || "starting");
        if (st === "crashed" || st === "error") {
          setBackendStatus(st);
          setVoiceState("error");
          setVoiceDetail(String(event.message || "Python backend stopped."));
          appendEntry("system", String(event.message || "Python backend exited."), mode);
        } else {
          setBackendStatus("starting");
        }
      } else if (type === "bridge_state") {
        setBackendStatus("ready");
        flushPendingCommands();
        if (typeof event.user_label === "string" && event.user_label && event.user_label !== "you") {
          setUserLabel(event.user_label);
        }
        const tts = event.tts as VoiceSetupReport["tts_capabilities"] | undefined;
        if (tts) {
          setVoices(tts.voices || []);
          setSelectedVoice(tts.selected_voice || "");
          setBengaliNote(tts.bengali_note || "");
        }
      } else if (type === "voice_state") {
        setVoiceState((event.state as VoiceState) || "idle");
        setVoiceDetail(String(event.detail || ""));
        if (event.state !== "listening") {
          setAudioLevel(0);
        }
      } else if (type === "audio_level") {
        setAudioLevel(Number(event.level || 0));
      } else if (type === "transcription") {
        const text = String(event.text || "").trim();
        const now = Date.now();
        if (
          text &&
          !(
            text.toLowerCase() === lastTranscriptRef.current.text.toLowerCase() &&
            now - lastTranscriptRef.current.ts < 2500
          )
        ) {
          lastTranscriptRef.current = { text, ts: now };
          appendEntry("user", text, "voice", `${userLabel} (voice)`);
        }
      } else if (type === "assistant_response") {
        const reqId = event.id ? String(event.id) : "";
        if (reqId) {
          if (processedIdsRef.current.has(reqId)) {
            return;
          }
          processedIdsRef.current.add(reqId);
        }
        const text = String(event.text || "").trim();
        const respMode = event.mode === "voice" ? "voice" : "text";
        if (text) {
          appendEntry("assistant", text, respMode, "Mehek");
        }
      } else if (type === "execution_status") {
        setExecStatus(String(event.status || "idle"));
      } else if (type === "provider_status") {
        setProviderStatus({
          provider: String(event.provider || ""),
          state: String(event.state || "running"),
          message: String(event.message || ""),
        });
      } else if (type === "mic_status") {
        setMuted(Boolean(event.muted));
      } else if (type === "setup_progress") {
        setSetupProgress({
          message: String(event.message || ""),
          percent: Number(event.percent || 0),
        });
      } else if (type === "setup_report") {
        const rep = event.report as VoiceSetupReport;
        setSetupReport(rep);
        setSetupProgress(null);
        if (rep?.tts_capabilities) {
          setVoices(rep.tts_capabilities.voices || []);
          setSelectedVoice(rep.tts_capabilities.selected_voice || "");
          setBengaliNote(rep.tts_capabilities.bengali_note || "");
        }
      } else if (type === "error") {
        appendEntry("system", `Error: ${String(event.message || "Unknown error")}`, mode);
      }
    });

    return () => unsubscribe();
  }, [appendEntry, flushPendingCommands, mode, sendCommand, userLabel]);

  const handleModeSwitch = (nextMode: InteractionMode) => {
    if (nextMode === mode) return;
    if (mode === "voice" && nextMode === "text") {
      // Safely stop active recording/TTS when returning to Text Mode
      sendCommand({ type: "voice_stop" });
    }
    setMode(nextMode);
  };

  const handleTextSubmit = () => {
    const trimmed = inputText.trim();
    if (!trimmed) return;
    reqCounterRef.current += 1;
    const reqId = `req-${Date.now()}-${reqCounterRef.current}`;
    appendEntry("user", trimmed, "text", userLabel);
    setCmdHistory((prev) => [trimmed, ...prev.slice(0, 49)]);
    setHistoryIdx(-1);
    setInputText("");
    const payload = { type: "command", id: reqId, text: trimmed, speak: false };
    if (backendStatus === "ready") {
      sendCommand(payload);
    } else {
      pendingQueueRef.current.push(payload);
      setExecStatus("queued");
    }
  };

  const handleTextareaKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleTextSubmit();
      return;
    }
    if (e.key === "ArrowUp" && !inputText) {
      e.preventDefault();
      const nextIdx = Math.min(historyIdx + 1, cmdHistory.length - 1);
      if (nextIdx >= 0 && cmdHistory[nextIdx]) {
        setHistoryIdx(nextIdx);
        setInputText(cmdHistory[nextIdx]);
      }
      return;
    }
    if (e.key === "ArrowDown" && historyIdx >= 0) {
      e.preventDefault();
      const nextIdx = historyIdx - 1;
      setHistoryIdx(nextIdx);
      setInputText(nextIdx >= 0 ? cmdHistory[nextIdx] : "");
    }
  };

  const handleCopy = (id: string, text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1500);
  };

  const applyTtsSettings = () => {
    sendCommand({
      type: "tts_config",
      voice_name: selectedVoice,
      speed: speechSpeed,
      volume: speechVolume,
      enabled: ttsEnabled,
    });
    sendCommand({ type: "language_set", language });
    setShowSettings(false);
  };

  const waveHeights = [0.45, 0.8, 1.0, 0.7, 0.9, 0.55, 0.75, 0.4];

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand-block">
          <img src={mehekIcon} alt="Mehek official icon" className="brand-logo" />
          <span className="brand-title">MEHEK</span>
          <span className="status-pill" data-testid="system-status">
            <span className={`status-dot ${backendStatus}`} />
            {backendStatus === "ready"
              ? `ONLINE · ${execStatus.toUpperCase()}`
              : backendStatus.toUpperCase()}
          </span>
          {providerStatus && (
            <span
              className={`provider-pill ${providerStatus.state}`}
              data-testid="provider-status"
            >
              {providerStatus.message}
            </span>
          )}
          {(backendStatus === "crashed" || backendStatus === "error") && (
            <button
              className="icon-btn danger"
              onClick={() => void window.mehekAPI?.restartBackend()}
            >
              <RotateCcw size={13} /> Restart Backend
            </button>
          )}
        </div>

        <nav className="mode-switch" aria-label="Interaction Mode">
          <button
            type="button"
            className={`mode-btn ${mode === "text" ? "active" : ""}`}
            onClick={() => handleModeSwitch("text")}
          >
            [ TEXT MODE ]
          </button>
          <button
            type="button"
            className={`mode-btn ${mode === "voice" ? "active" : ""}`}
            onClick={() => handleModeSwitch("voice")}
          >
            [ VOICE MODE ]
          </button>
        </nav>

        <div className="top-actions">
          <button
            type="button"
            className="icon-btn"
            onClick={() => {
              setShowWizard(true);
              sendCommand({ type: "setup_inspect" });
            }}
          >
            <Wrench size={14} /> Voice Setup
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={() => {
              setShowSettings(true);
              sendCommand({ type: "get_state" });
            }}
          >
            <Settings size={14} /> Settings
          </button>
        </div>
      </header>

      <main className="terminal-panel" aria-label="Shared Conversation Terminal">
        {entries.length === 0 ? (
          <div className="terminal-empty">
            Mehek terminal ready. Switch freely between Text Mode and Voice Mode — conversation
            history and pending actions stay intact. (Ctrl+L to clear output)
          </div>
        ) : (
          entries.map((entry) => (
            <div key={entry.id} className="terminal-entry">
              <div className="terminal-entry-body">
                <span className={`entry-speaker ${entry.role}`}>
                  {entry.label || (entry.role === "user" ? userLabel : "Mehek")}:
                </span>
                <span>{entry.text}</span>
              </div>
              {entry.role === "assistant" && (
                <button
                  type="button"
                  className="copy-btn"
                  onClick={() => handleCopy(entry.id, entry.text)}
                  aria-label="Copy response"
                >
                  {copiedId === entry.id ? <Check size={12} /> : <Copy size={12} />}
                </button>
              )}
            </div>
          ))
        )}
        <div ref={terminalEndRef} />
      </main>

      <footer className="bottom-dock">
        {mode === "text" ? (
          <div>
            <div className="text-input-row">
              <textarea
                className="terminal-textarea"
                placeholder="Type a command or question... (Enter to send, Shift+Enter for newline)"
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                onKeyDown={handleTextareaKeyDown}
                rows={1}
              />
              <button
                type="button"
                className="primary-btn"
                onClick={handleTextSubmit}
                disabled={!inputText.trim()}
              >
                <Send size={14} /> Send
              </button>
            </div>
            <div className="hint-bar">
              <span>Enter: submit · Shift+Enter: newline · Up/Down: history · Ctrl+L: clear</span>
              <span>Language: {language.toUpperCase()}</span>
            </div>
          </div>
        ) : (
          <div className="voice-panel" data-testid="voice-panel">
            <div className="voice-status-row">
              <div className={`voice-badge ${voiceState}`} data-testid="voice-state">
                <Radio size={15} />
                <span>
                  {voiceState.toUpperCase()}
                  {voiceDetail ? ` — ${voiceDetail}` : ""}
                </span>
              </div>

              <div className="waveform" aria-label="Audio level">
                {waveHeights.map((mult, idx) => {
                  const activeBoost =
                    voiceState === "listening"
                      ? Math.max(4, Math.round((0.15 + audioLevel) * 26 * mult))
                      : voiceState === "speaking"
                        ? Math.round(18 * mult)
                        : 4;
                  return (
                    <span
                      key={idx}
                      className="wave-bar"
                      style={{ height: `${Math.min(26, activeBoost)}px` }}
                    />
                  );
                })}
              </div>
            </div>

            <div className="voice-controls">
              {voiceState !== "listening" ? (
                <button
                  type="button"
                  className="primary-btn"
                  onClick={() => sendCommand({ type: "voice_start" })}
                >
                  <Mic size={14} /> Start Voice Session
                </button>
              ) : (
                <button
                  type="button"
                  className="icon-btn danger"
                  onClick={() => sendCommand({ type: "voice_stop" })}
                >
                  <Square size={14} /> Stop Listening
                </button>
              )}

              <button
                type="button"
                className="secondary-btn"
                onMouseDown={() => sendCommand({ type: "voice_ptt_start" })}
                onMouseUp={() => sendCommand({ type: "voice_ptt_stop" })}
                onClick={() => {
                  if (voiceState === "idle") {
                    sendCommand({ type: "voice_ptt_start" });
                  } else if (voiceState === "listening") {
                    sendCommand({ type: "voice_ptt_stop" });
                  }
                }}
              >
                <Mic size={14} /> Push-to-Talk
              </button>

              <button
                type="button"
                className="secondary-btn"
                onClick={() => sendCommand({ type: "voice_mute", muted: !muted })}
              >
                {muted ? <MicOff size={14} /> : <Mic size={14} />}
                {muted ? "Unmute Mic" : "Mute Mic"}
              </button>

              {voiceState === "speaking" && (
                <button
                  type="button"
                  className="icon-btn danger"
                  onClick={() => sendCommand({ type: "tts_stop" })}
                >
                  <VolumeX size={14} /> Stop Speaking
                </button>
              )}

              <button
                type="button"
                className="secondary-btn"
                onClick={() => handleModeSwitch("text")}
              >
                Return to Text Mode
              </button>
            </div>
          </div>
        )}
      </footer>

      {showSettings && (
        <div className="modal-backdrop">
          <div className="modal-card">
            <div className="modal-header">
              <div style={{ display: "flex", alignItems: "center", gap: "10px" }}>
                <img src={mehekIcon} alt="Mehek" className="brand-logo" />
                <strong>Voice & Speech Settings</strong>
              </div>
              <button className="copy-btn" onClick={() => setShowSettings(false)}>
                Close
              </button>
            </div>

            <div className="field-group">
              <label>Recognition Language (Offline Faster-Whisper)</label>
              <select value={language} onChange={(e) => setLanguage(e.target.value)}>
                <option value="en">English (en)</option>
                <option value="bn">Bengali (bn — offline multilingual)</option>
                <option value="auto">Auto-detect</option>
              </select>
            </div>

            <div className="field-group">
              <label>
                <input
                  type="checkbox"
                  checked={ttsEnabled}
                  onChange={(e) => setTtsEnabled(e.target.checked)}
                />{" "}
                Enable Spoken Output (Offline TTS)
              </label>
            </div>

            <div className="field-group">
              <label>Windows Offline Voice</label>
              <select value={selectedVoice} onChange={(e) => setSelectedVoice(e.target.value)}>
                {voices.map((v) => (
                  <option key={v.id} value={v.name}>
                    {v.name} ({v.language})
                  </option>
                ))}
              </select>
            </div>

            <div className="field-group">
              <label>Speech Speed: {speechSpeed.toFixed(1)}x</label>
              <input
                type="range"
                min="0.6"
                max="1.8"
                step="0.1"
                value={speechSpeed}
                onChange={(e) => setSpeechSpeed(Number(e.target.value))}
              />
            </div>

            <div className="field-group">
              <label>Speech Volume: {speechVolume}%</label>
              <input
                type="range"
                min="0"
                max="100"
                step="5"
                value={speechVolume}
                onChange={(e) => setSpeechVolume(Number(e.target.value))}
              />
            </div>

            {bengaliNote && (
              <p style={{ fontSize: "12px", color: "var(--accent-amber)" }}>{bengaliNote}</p>
            )}

            <div style={{ display: "flex", gap: "10px", marginTop: "14px" }}>
              <button className="primary-btn" onClick={applyTtsSettings}>
                Save Settings
              </button>
              <button className="secondary-btn" onClick={() => sendCommand({ type: "tts_test" })}>
                <Volume2 size={14} /> Test Voice
              </button>
            </div>

            <div className="about-card">
              <img src={mehekIcon} alt="Only Mehek" className="brand-logo-lg" />
              <div style={{ fontSize: "12.5px", lineHeight: 1.5 }}>
                <div><strong>Only Mehek</strong> · v1.0.0</div>
                <div style={{ color: "var(--text-secondary)" }}>
                  Openroot Systems
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {showWizard && (
        <div className="modal-backdrop">
          <div className="modal-card">
            <div className="modal-header">
              <strong>First-Run Voice Setup Wizard</strong>
              <button className="copy-btn" onClick={() => setShowWizard(false)}>
                Close
              </button>
            </div>

            {setupProgress && (
              <div style={{ marginBottom: "12px", fontSize: "13px", color: "var(--accent-blue)" }}>
                {setupProgress.message} ({setupProgress.percent}%)
              </div>
            )}

            {setupReport ? (
              <div style={{ fontSize: "13px", lineHeight: 1.6 }}>
                <div>
                  <strong>Hardware:</strong> {setupReport.hardware.cpu_cores} CPU cores,{" "}
                  {setupReport.hardware.total_ram_gb} GB RAM,{" "}
                  {setupReport.hardware.has_gpu
                    ? `GPU: ${setupReport.hardware.gpu_name}`
                    : "CPU-only"}
                </div>
                <div>
                  <strong>Selected Multilingual Whisper Model:</strong> {setupReport.whisper_model}{" "}
                  ({setupReport.whisper_cached ? "Cached locally" : "Not yet downloaded"})
                </div>
                <div>
                  <strong>Microphone:</strong>{" "}
                  {setupReport.microphone_available
                    ? `${setupReport.microphone_devices.length} device(s) detected`
                    : "Unavailable"}
                </div>
                <div>
                  <strong>English Offline TTS:</strong>{" "}
                  {setupReport.tts_capabilities.english_available ? "Available" : "Unavailable"}
                </div>
                <div>
                  <strong>Bengali Offline TTS:</strong>{" "}
                  {setupReport.bengali_tts_evaluation.supported
                    ? "Available"
                    : setupReport.bengali_tts_evaluation.reason}
                </div>
              </div>
            ) : (
              <div style={{ fontSize: "13px", color: "var(--text-secondary)" }}>
                Inspecting hardware and voice capabilities...
              </div>
            )}

            <div style={{ display: "flex", gap: "10px", marginTop: "16px" }}>
              <button className="primary-btn" onClick={() => sendCommand({ type: "setup_run" })}>
                Run Automated Voice Setup
              </button>
              <button className="secondary-btn" onClick={() => sendCommand({ type: "tts_test" })}>
                Test English Speech
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
