import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  Check,
  Copy,
  Mic,
  MicOff,
  Radio,
  RotateCcw,
  Send,
  Settings,
  Square,
  VolumeX,
} from "lucide-react";
import type {
  InteractionMode,
  SettingsSnapshot,
  TTSVoiceInfo,
  TerminalEntry,
  VoiceSetupReport,
  VoiceState,
} from "./types";
import {
  SystemIntelligenceMonitor,
  type ProviderStatusInfo,
  type SessionMetrics,
} from "./components/SystemIntelligenceMonitor";
import { SettingsCentre } from "./components/SettingsCentre";
import { ThemeProvider } from "./theme/ThemeProvider";
import mehekIcon from "../assets/branding/only-mehek-original.png";

const MODE_STORAGE_KEY = "mehek_interaction_mode";

function formatNow(): string {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function App() {
  return (
    <ThemeProvider>
      <AppContent />
    </ThemeProvider>
  );
}

function AppContent() {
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
  const [providerStatus, setProviderStatus] = useState<ProviderStatusInfo | null>(null);
  const [showMonitor, setShowMonitor] = useState<boolean>(true);
  const [currentTask, setCurrentTask] = useState<string>("");
  const [routeTrace, setRouteTrace] = useState<string[]>([]);
  const [metrics, setMetrics] = useState<SessionMetrics>({
    totalCommands: 0,
    obliqueHandled: 0,
    cloudHandled: 0,
    apiAvoided: 0,
    lastLatencyMs: null,
  });
  const cmdStartRef = useRef<number | null>(null);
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

  // Settings Centre
  const [showSettings, setShowSettings] = useState<boolean>(false);
  const [settingsSnapshot, setSettingsSnapshot] = useState<SettingsSnapshot | null>(null);
  const [voices, setVoices] = useState<TTSVoiceInfo[]>([]);
  const [selectedVoiceId, setSelectedVoiceId] = useState<string>("");
  const [selectedVoice, setSelectedVoice] = useState<string>("");
  const [autoLangRouting, setAutoLangRouting] = useState<boolean>(true);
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
        if (event.settings_snapshot && typeof event.settings_snapshot === "object") {
          setSettingsSnapshot(event.settings_snapshot as SettingsSnapshot);
        }
        const tts = event.tts as VoiceSetupReport["tts_capabilities"] | undefined;
        if (tts) {
          setVoices(tts.voices || []);
          setSelectedVoiceId(tts.selected_voice_id || "");
          setSelectedVoice(tts.selected_voice || "");
          setBengaliNote(tts.bengali_note || "");
          if (typeof tts.speed === "number") setSpeechSpeed(tts.speed);
          if (typeof tts.volume === "number") setSpeechVolume(tts.volume);
          if (typeof tts.enabled === "boolean") setTtsEnabled(tts.enabled);
          if (typeof tts.language === "string" && tts.language) setLanguage(tts.language);
          if (typeof tts.auto_language_routing === "boolean") {
            setAutoLangRouting(tts.auto_language_routing);
          }
        }
      } else if (type === "operating_mode_updated") {
        if (event.settings_snapshot && typeof event.settings_snapshot === "object") {
          setSettingsSnapshot(event.settings_snapshot as SettingsSnapshot);
        }
      } else if (type === "tts_config_updated") {
        const tts = event.tts as VoiceSetupReport["tts_capabilities"] | undefined;
        if (tts) {
          setVoices(tts.voices || []);
          setSelectedVoiceId(tts.selected_voice_id || "");
          setSelectedVoice(tts.selected_voice || "");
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
          if (cmdStartRef.current !== null) {
            const elapsed = Math.round(performance.now() - cmdStartRef.current);
            cmdStartRef.current = null;
            setMetrics((prev) => ({ ...prev, lastLatencyMs: elapsed }));
          }
        }
      } else if (type === "execution_status") {
        setExecStatus(String(event.status || "idle"));
      } else if (type === "provider_status") {
        const prov = String(event.provider || "");
        const st = String(event.state || "running");
        const msg = String(event.message || "");
        setProviderStatus({ provider: prov, state: st, message: msg });
        const label = `${prov.toUpperCase()} (${st.toUpperCase()})`;
        setRouteTrace((prev) => {
          if (st === "running" && prov === "oblique_ai") {
            return [label];
          }
          if (prev[prev.length - 1] === label) return prev;
          return [...prev, label];
        });
        if (st === "completed") {
          setMetrics((prev) => {
            const isOblique = prov === "oblique_ai";
            return {
              ...prev,
              obliqueHandled: prev.obliqueHandled + (isOblique ? 1 : 0),
              apiAvoided: prev.apiAvoided + (isOblique ? 1 : 0),
              cloudHandled: prev.cloudHandled + (isOblique ? 0 : 1),
            };
          });
        }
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
    cmdStartRef.current = performance.now();
    setCurrentTask(trimmed);
    setRouteTrace([]);
    setMetrics((prev) => ({ ...prev, totalCommands: prev.totalCommands + 1 }));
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

  const handleExportConversation = () => {
    const blob = new Blob([JSON.stringify(entries, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `only-mehek-conversation-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const selectVoiceOption = (voice: TTSVoiceInfo) => {
    setSelectedVoiceId(voice.id);
    setSelectedVoice(voice.name);
    sendCommand({
      type: "tts_config",
      voice_id: voice.id,
      voice_name: voice.name,
      speed: speechSpeed,
      volume: speechVolume,
      enabled: ttsEnabled,
      language,
      auto_language_routing: autoLangRouting,
    });
  };

  const waveHeights = [0.45, 0.8, 1.0, 0.7, 0.9, 0.55, 0.75, 0.4];

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand-block">
          <img src={mehekIcon} alt="Mehek official icon" className="brand-logo" />
          <div className="brand-wordmark">
            <span className="brand-title">ONLY MEHEK</span>
            <span className="brand-org">OPENROOT SYSTEMS</span>
          </div>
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
            className={`icon-btn ${showMonitor ? "mint" : ""}`}
            onClick={() => setShowMonitor((v) => !v)}
            title="Toggle System Intelligence Monitor"
          >
            <Activity size={14} /> Monitor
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

      <div className="workspace-grid">
        <div className="console-column">
          <main className="terminal-panel" aria-label="Shared Conversation Terminal">
            {entries.length === 0 ? (
              <div className="terminal-empty">
                Only Mehek intelligence console ready. Switch freely between Text Mode and Voice
                Mode — conversation history and pending actions stay intact. (Ctrl+L to clear)
              </div>
            ) : (
              entries.map((entry) => (
                <div key={entry.id} className={`terminal-entry role-${entry.role}`}>
                  <div className="terminal-entry-body">
                    <div className="entry-meta">
                      <span className={`entry-speaker ${entry.role}`}>
                        {entry.label || (entry.role === "user" ? userLabel : "Mehek")}
                      </span>
                      <span className="entry-time">{entry.timestamp}</span>
                    </div>
                    <span className="entry-text">{entry.text}</span>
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
        </div>

        {showMonitor && (
          <SystemIntelligenceMonitor
            backendStatus={backendStatus}
            execStatus={execStatus}
            providerStatus={providerStatus}
            routeTrace={routeTrace}
            currentTask={currentTask}
            voiceState={voiceState}
            voiceDetail={voiceDetail}
            muted={muted}
            language={language}
            mode={mode}
            metrics={metrics}
            groqPool={settingsSnapshot?.ai_providers?.groq_pool}
            operatingMode={settingsSnapshot?.ai_providers?.operating_mode}
            ollamaStatus={settingsSnapshot?.ai_providers?.ollama}
          />
        )}
      </div>

      {showSettings && (
        <SettingsCentre
          userLabel={userLabel}
          mode={mode}
          showMonitor={showMonitor}
          onToggleMonitor={() => setShowMonitor((v) => !v)}
          onSwitchMode={handleModeSwitch}
          onClearConversation={() => setEntries([])}
          onExportConversation={handleExportConversation}
          onClose={() => setShowSettings(false)}
          sendCommand={sendCommand}
          language={language}
          onChangeLanguage={setLanguage}
          ttsEnabled={ttsEnabled}
          onChangeTtsEnabled={setTtsEnabled}
          voices={voices}
          selectedVoiceId={selectedVoiceId}
          selectedVoice={selectedVoice}
          onSelectVoice={selectVoiceOption}
          speechSpeed={speechSpeed}
          onChangeSpeechSpeed={setSpeechSpeed}
          speechVolume={speechVolume}
          onChangeSpeechVolume={setSpeechVolume}
          autoLangRouting={autoLangRouting}
          onChangeAutoLangRouting={setAutoLangRouting}
          bengaliNote={bengaliNote}
          voiceState={voiceState}
          muted={muted}
          setupReport={setupReport}
          setupProgress={setupProgress}
          snapshot={settingsSnapshot}
        />
      )}
    </div>
  );
}

export default App;
