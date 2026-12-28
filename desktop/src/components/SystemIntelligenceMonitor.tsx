import React from "react";
import type {
  GroqPoolStatus,
  InteractionMode,
  OllamaStatus,
  OperatingModeStatus,
  VoiceState,
} from "../types";

export interface ProviderStatusInfo {
  provider: string;
  state: string;
  message: string;
}

export interface SessionMetrics {
  totalCommands: number;
  obliqueHandled: number;
  cloudHandled: number;
  apiAvoided: number;
  lastLatencyMs: number | null;
}

interface SystemIntelligenceMonitorProps {
  backendStatus: "starting" | "ready" | "crashed" | "error";
  execStatus: string;
  providerStatus: ProviderStatusInfo | null;
  routeTrace: string[];
  currentTask: string;
  voiceState: VoiceState;
  voiceDetail: string;
  muted: boolean;
  language: string;
  mode: InteractionMode;
  metrics: SessionMetrics;
  groqPool?: GroqPoolStatus;
  operatingMode?: OperatingModeStatus;
  ollamaStatus?: OllamaStatus;
}

function runtimeLabel(status: "starting" | "ready" | "crashed" | "error"): string {
  if (status === "ready") return "ONLINE";
  if (status === "starting") return "STARTING";
  if (status === "crashed") return "OFFLINE · CRASHED";
  return "ERROR";
}

function runtimeAccent(status: "starting" | "ready" | "crashed" | "error"): string {
  if (status === "ready") return "mint";
  if (status === "starting") return "yellow";
  return "coral";
}

function providerDisplay(provider: string): { title: string; subtitle: string; accent: string } {
  const key = provider.toLowerCase();
  if (key === "oblique_ai" || key === "oblique") {
    return { title: "OBLIQUE AI", subtitle: "DETERMINISTIC ENGINE", accent: "violet" };
  }
  if (key === "groq") {
    return { title: "GROQ", subtitle: "CLOUD REASONING", accent: "blue" };
  }
  if (key === "gemini") {
    return { title: "GEMINI", subtitle: "ADVANCED REASONING", accent: "mint" };
  }
  if (key === "ollama" || key === "local_ollama") {
    return { title: "OLLAMA / QWEN", subtitle: "LOCAL ON-DEVICE AI", accent: "violet" };
  }
  return { title: "STANDBY", subtitle: "AWAITING INPUT", accent: "muted" };
}

function execAccent(execStatus: string): string {
  const s = execStatus.toLowerCase();
  if (s === "completed" || s === "success") return "mint";
  if (s === "executing" || s === "processing" || s === "queued" || s === "verifying") return "yellow";
  if (s === "failed" || s === "error") return "coral";
  return "muted";
}

function voiceAccent(voiceState: VoiceState): string {
  if (voiceState === "listening") return "mint";
  if (voiceState === "processing") return "yellow";
  if (voiceState === "speaking") return "violet";
  if (voiceState === "error" || voiceState === "microphone_unavailable") return "coral";
  return "muted";
}

export function SystemIntelligenceMonitor({
  backendStatus,
  execStatus,
  providerStatus,
  routeTrace,
  currentTask,
  voiceState,
  voiceDetail,
  muted,
  language,
  mode,
  metrics,
  groqPool,
  operatingMode,
  ollamaStatus,
}: SystemIntelligenceMonitorProps) {
  const activeEngine = providerDisplay(providerStatus?.provider || "");
  const rtAccent = runtimeAccent(backendStatus);
  const exAccent = execAccent(execStatus);
  const vcAccent = voiceAccent(voiceState);

  return (
    <aside className="intel-monitor" aria-label="System Intelligence Monitor" data-testid="intel-monitor">
      <div className="intel-header">
        <span className="intel-title">SYSTEM INTELLIGENCE</span>
        <span className="intel-sub">{mode.toUpperCase()} CONSOLE</span>
      </div>

      {/* OPERATING MODE */}
      <section className="intel-module" data-testid="operating-mode-monitor">
        <div className="intel-module-label">OPERATING MODE</div>
        <div className="intel-status-row">
          <span
            className={`square-marker ${
              operatingMode?.mode === "private"
                ? "bg-mint"
                : operatingMode?.mode === "internet"
                  ? "bg-blue"
                  : "bg-violet"
            }`}
          />
          <span className="intel-status-value">
            {(operatingMode?.mode || "adaptive").toUpperCase()} MODE
          </span>
        </div>
        <div className="intel-kv" style={{ marginTop: "6px" }}>
          <span className="intel-k">GROQ / GEMINI</span>
          <span className="intel-v">
            {operatingMode?.mode === "private" ? "BLOCKED" : "PERMITTED"}
          </span>
        </div>
        <div className="intel-kv">
          <span className="intel-k">LOCAL QWEN</span>
          <span className="intel-v">
            {ollamaStatus?.qwen_available
              ? ollamaStatus.selected_model || "Available"
              : ollamaStatus?.service_running
                ? "No Qwen tag"
                : "Offline"}
          </span>
        </div>
      </section>

      {/* MODULE A — RUNTIME STATUS */}
      <section className="intel-module">
        <div className="intel-module-label">MODULE A · SYSTEM RUNTIME</div>
        <div className={`intel-status-row accent-${rtAccent}`} data-testid="system-status">
          <span className={`square-marker bg-${rtAccent}`} />
          <span className="intel-status-value">{runtimeLabel(backendStatus)}</span>
        </div>
      </section>

      {/* MODULE B — ACTIVE INTELLIGENCE ENGINE */}
      <section className="intel-module">
        <div className="intel-module-label">MODULE B · ACTIVE ENGINE</div>
        <div className={`intel-engine-block accent-${activeEngine.accent}`}>
          <div className="intel-engine-head">
            <span className={`square-marker bg-${activeEngine.accent}`} />
            <strong>{activeEngine.title}</strong>
          </div>
          <div className="intel-engine-sub">{activeEngine.subtitle}</div>
          <div className="intel-engine-msg" data-testid="provider-status">
            {providerStatus?.message || "Ready for deterministic or cloud routing"}
          </div>
        </div>
      </section>

      {/* MODULE C — EXECUTION STATE */}
      <section className="intel-module">
        <div className="intel-module-label">MODULE C · EXECUTION STATE</div>
        <div className={`intel-status-row accent-${exAccent}`} data-testid="execution-state">
          <span className={`square-marker bg-${exAccent}`} />
          <span className="intel-status-value">{execStatus.toUpperCase()}</span>
        </div>
      </section>

      {/* MODULE D — CURRENT TASK */}
      <section className="intel-module">
        <div className="intel-module-label">MODULE D · CURRENT TASK</div>
        <div className="intel-kv">
          <span className="intel-k">COMMAND</span>
          <span className="intel-v">{currentTask || "—"}</span>
        </div>
        <div className="intel-kv">
          <span className="intel-k">STAGE</span>
          <span className="intel-v">{execStatus.toUpperCase()}</span>
        </div>
      </section>

      {/* MODULE E — INTELLIGENCE ROUTING */}
      <section className="intel-module">
        <div className="intel-module-label">MODULE E · INTELLIGENCE ROUTING</div>
        {routeTrace.length === 0 ? (
          <div className="intel-muted">Awaiting command execution</div>
        ) : (
          <div className="intel-route-chain">
            {routeTrace.map((step, idx) => (
              <div key={`${step}-${idx}`} className="intel-route-step">
                <span className="square-marker bg-blue" />
                <span>{step}</span>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* MODULE F — PERFORMANCE METRICS */}
      <section className="intel-module">
        <div className="intel-module-label">MODULE F · PERFORMANCE METRICS</div>
        <div className="intel-metrics-grid">
          <div className="intel-metric-cell">
            <span className="metric-num">{metrics.totalCommands}</span>
            <span className="metric-lbl">COMMANDS</span>
          </div>
          <div className="intel-metric-cell">
            <span className="metric-num text-mint">{metrics.apiAvoided}</span>
            <span className="metric-lbl">API AVOIDED</span>
          </div>
          <div className="intel-metric-cell">
            <span className="metric-num text-violet">{metrics.obliqueHandled}</span>
            <span className="metric-lbl">OBLIQUE</span>
          </div>
          <div className="intel-metric-cell">
            <span className="metric-num text-blue">{metrics.cloudHandled}</span>
            <span className="metric-lbl">CLOUD</span>
          </div>
        </div>
        {metrics.lastLatencyMs !== null && (
          <div className="intel-kv" style={{ marginTop: "8px" }}>
            <span className="intel-k">LAST LATENCY</span>
            <span className="intel-v">{metrics.lastLatencyMs} ms</span>
          </div>
        )}
      </section>

      {/* MODULE G — VOICE STATUS */}
      <section className="intel-module">
        <div className="intel-module-label">MODULE G · VOICE SUBSYSTEM</div>
        <div className={`intel-status-row accent-${vcAccent}`}>
          <span className={`square-marker bg-${vcAccent}`} />
          <span className="intel-status-value">
            {voiceState.toUpperCase()}
            {voiceDetail ? ` · ${voiceDetail}` : ""}
          </span>
        </div>
        <div className="intel-kv" style={{ marginTop: "6px" }}>
          <span className="intel-k">MIC</span>
          <span className="intel-v">{muted ? "MUTED" : "READY"}</span>
        </div>
        <div className="intel-kv">
          <span className="intel-k">LANG</span>
          <span className="intel-v">{language.toUpperCase()}</span>
        </div>
      </section>

      {/* MODULE H — GROQ MULTI-MODEL POOL */}
      <section className="intel-module" data-testid="groq-pool-module">
        <div className="intel-module-label">MODULE H · GROQ MULTI-MODEL POOL</div>
        {!groqPool || !groqPool.models || groqPool.models.length === 0 ? (
          <div className="intel-muted">Pool telemetry loads on backend ready</div>
        ) : (
          <div className="intel-route-chain">
            {groqPool.last_switch_event && (
              <div className="intel-muted" style={{ color: "var(--mehek-yellow)" }}>
                {groqPool.last_switch_event}
              </div>
            )}
            {groqPool.models.map((m) => (
              <div key={m.model_id} className="intel-route-step" style={{ justifyContent: "space-between" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "6px", minWidth: 0 }}>
                  <span className={`square-marker ${m.eligible ? "bg-mint" : "bg-coral"}`} />
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {m.display_name}
                  </span>
                </div>
                <span className="intel-muted" style={{ flexShrink: 0 }}>
                  {m.cooldown_seconds > 0
                    ? `CD ${m.cooldown_seconds}s`
                    : `${m.rpd_used}/${m.rpd_soft_limit}`}
                </span>
              </div>
            ))}
          </div>
        )}
      </section>
    </aside>
  );
}
