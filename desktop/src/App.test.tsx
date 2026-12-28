import React from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import App from "./App";

describe("Mehek Desktop Dual-Mode UI", () => {
  let eventListener: ((event: Record<string, unknown>) => void) | null = null;
  let sentCommands: Record<string, unknown>[] = [];

  beforeEach(() => {
    window.localStorage.clear();
    sentCommands = [];
    eventListener = null;

    window.mehekAPI = {
      sendCommand: vi.fn(async (cmd) => {
        sentCommands.push(cmd);
        return { ok: true };
      }),
      restartBackend: vi.fn(async () => ({ ok: true })),
      onEvent: vi.fn((cb) => {
        eventListener = cb;
        return () => {
          eventListener = null;
        };
      }),
    };
  });

  it("transitions from STARTING to ONLINE on ready, queues early commands, and preserves history", () => {
    render(<App />);
    expect(screen.getByAltText("Mehek official icon")).toBeInTheDocument();
    expect(screen.getByTestId("system-status")).toHaveTextContent("STARTING");

    const input = screen.getByPlaceholderText(/Type a command/i);
    fireEvent.change(input, { target: { value: "Open Chrome" } });
    fireEvent.keyDown(input, { key: "Enter", shiftKey: false });

    // Queued until READY arrives
    expect(sentCommands).toHaveLength(0);

    act(() => {
      eventListener?.({ type: "ready", voice_state: "idle" });
    });
    expect(screen.getByTestId("system-status")).toHaveTextContent("ONLINE");
    expect(sentCommands.some((c) => c.type === "command" && c.text === "Open Chrome" && typeof c.id === "string")).toBe(true);
    expect(screen.getAllByText("Open Chrome").length).toBeGreaterThanOrEqual(1);

    act(() => {
      eventListener?.({ type: "assistant_response", id: "r1", text: "Opened Chrome.", mode: "text" });
      eventListener?.({ type: "assistant_response", id: "r1", text: "Opened Chrome.", mode: "text" });
    });
    expect(screen.getAllByText("Opened Chrome.")).toHaveLength(1);

    // Switch to Voice Mode — conversation history stays visible
    fireEvent.click(screen.getByText("[ VOICE MODE ]"));
    expect(screen.getByTestId("voice-panel")).toBeInTheDocument();
    expect(screen.getAllByText("Open Chrome").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("Opened Chrome.")).toBeInTheDocument();
  });

  it("handles Voice State Machine transitions, duplicate prevention, and backend crash", () => {
    render(<App />);
    fireEvent.click(screen.getByText("[ VOICE MODE ]"));

    fireEvent.click(screen.getByText("Start Voice Session"));
    expect(sentCommands).toContainEqual({ type: "voice_start" });

    act(() => {
      eventListener?.({ type: "voice_state", state: "listening" });
    });
    expect(screen.getByTestId("voice-state")).toHaveTextContent("LISTENING");

    act(() => {
      eventListener?.({ type: "voice_state", state: "processing" });
      eventListener?.({ type: "transcription", text: "Open YouTube", language: "en" });
      eventListener?.({ type: "transcription", text: "Open YouTube", language: "en" }); // duplicate
    });
    expect(screen.getAllByText("Open YouTube")).toHaveLength(1);

    act(() => {
      eventListener?.({ type: "voice_state", state: "speaking" });
      eventListener?.({ type: "assistant_response", text: "Opened YouTube.", mode: "voice" });
    });
    expect(screen.getByTestId("voice-state")).toHaveTextContent("SPEAKING");

    fireEvent.click(screen.getByText("Stop Speaking"));
    expect(sentCommands).toContainEqual({ type: "tts_stop" });

    // Switching back to Text Mode stops active voice session
    fireEvent.click(screen.getByText("[ TEXT MODE ]"));
    expect(sentCommands).toContainEqual({ type: "voice_stop" });

    // Backend crash displays Restart Backend control
    act(() => {
      eventListener?.({ type: "backend_status", status: "crashed", message: "Python exited." });
    });
    expect(screen.getByText("Restart Backend")).toBeInTheDocument();
  });

  it("displays live Oblique AI, Groq, and Gemini provider status indicators", () => {
    render(<App />);
    act(() => {
      eventListener?.({ type: "ready", voice_state: "idle" });
      eventListener?.({ type: "provider_status", provider: "oblique_ai", state: "running", message: "Oblique AI is running" });
    });
    expect(screen.getByTestId("provider-status")).toHaveTextContent("Oblique AI is running");

    act(() => {
      eventListener?.({ type: "provider_status", provider: "groq", state: "running", message: "Groq is running" });
    });
    expect(screen.getByTestId("provider-status")).toHaveTextContent("Groq is running");

    act(() => {
      eventListener?.({ type: "provider_status", provider: "groq", state: "unavailable", message: "Groq is unavailable. Switching to Gemini..." });
    });
    expect(screen.getByTestId("provider-status")).toHaveTextContent("Groq is unavailable. Switching to Gemini...");

    act(() => {
      eventListener?.({ type: "provider_status", provider: "gemini", state: "running", message: "Gemini is running" });
    });
    expect(screen.getByTestId("provider-status")).toHaveTextContent("Gemini is running");

    // Preserved in Voice Mode too
    fireEvent.click(screen.getByText("[ VOICE MODE ]"));
    expect(screen.getByTestId("provider-status")).toHaveTextContent("Gemini is running");
  });

  it("renders the System Intelligence Monitor modules and separates runtime from execution state", () => {
    render(<App />);
    const monitor = screen.getByTestId("intel-monitor");
    expect(monitor).toBeInTheDocument();
    expect(screen.getByText("SYSTEM INTELLIGENCE")).toBeInTheDocument();
    expect(screen.getByText("MODULE A · SYSTEM RUNTIME")).toBeInTheDocument();
    expect(screen.getByText("MODULE B · ACTIVE ENGINE")).toBeInTheDocument();
    expect(screen.getByText("MODULE C · EXECUTION STATE")).toBeInTheDocument();
    expect(screen.getByText("MODULE D · CURRENT TASK")).toBeInTheDocument();
    expect(screen.getByText("MODULE E · INTELLIGENCE ROUTING")).toBeInTheDocument();
    expect(screen.getByText("MODULE F · PERFORMANCE METRICS")).toBeInTheDocument();
    expect(screen.getByText("MODULE G · VOICE SUBSYSTEM")).toBeInTheDocument();

    // Old top-header combined ONLINE · COMPLETED capsule must not exist
    expect(screen.queryByText(/ONLINE · COMPLETED/i)).not.toBeInTheDocument();

    act(() => {
      eventListener?.({ type: "ready", voice_state: "idle" });
      eventListener?.({ type: "execution_status", status: "executing" });
    });
    expect(screen.getByTestId("system-status")).toHaveTextContent("ONLINE");
    expect(screen.getByTestId("execution-state")).toHaveTextContent("EXECUTING");
  });

  it("reorganizes Settings into 9 modular sections, removes top Voice Setup button, and centralizes Voice & Speech", () => {
    render(<App />);
    // Standalone Voice Setup button must not appear in the main header
    expect(screen.queryByText("Voice Setup")).not.toBeInTheDocument();

    act(() => {
      eventListener?.({
        type: "bridge_state",
        user_label: "somu",
        tts: {
          selected_voice_id: "piper:libritts:4",
          selected_voice: "Mehek — Soft & Natural",
          voices: [
            {
              id: "piper:libritts:4",
              name: "Mehek — Soft & Natural",
              language: "en-US",
              engine: "piper",
              gender: "Female",
              style: "Soft & Natural Female",
              offline: true,
            },
            {
              id: "sapi5:TTS_MS_EN-US_ZIRA_11.0",
              name: "Microsoft Zira Desktop",
              language: "en-US",
              engine: "sapi5",
              gender: "Female",
              style: "Professional Female",
              offline: true,
            },
          ],
          rate: 0,
          volume: 100,
          english_available: true,
          bengali_available: false,
          bengali_note: "No offline Bengali TTS voice installed.",
        },
      });
    });

    fireEvent.click(screen.getByText("Settings"));
    expect(screen.getByTestId("settings-centre")).toBeInTheDocument();

    for (const label of [
      "GENERAL",
      "APPEARANCE",
      "APPLICATION CONTROLS",
      "VOICE & SPEECH",
      "AI & PROVIDERS",
      "BROWSER & PROFILES",
      "AUTOMATION & PERMISSIONS",
      "MEMORY & PERSONALIZATION",
      "PRIVACY & DATA",
      "ABOUT & UPDATES",
    ]) {
      expect(screen.getAllByText(label).length).toBeGreaterThanOrEqual(1);
    }

    // Navigate to APPEARANCE and test Theme Gallery + Accent Colour
    fireEvent.click(screen.getByText("APPEARANCE"));
    expect(screen.getByTestId("appearance-settings")).toBeInTheDocument();
    expect(screen.getByTestId("theme-gallery-grid")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("theme-card-nord-frost"));
    expect(document.documentElement.getAttribute("data-theme")).toBe("nord-frost");
    fireEvent.click(screen.getByTestId("accent-violet"));
    expect(document.documentElement.style.getPropertyValue("--color-accent")).toBe("#7A63F5");
    fireEvent.click(screen.getByText("Reset to Theme Default"));
    expect(document.documentElement.style.getPropertyValue("--color-accent")).toBe("#5E81AC");

    // Navigate to APPLICATION CONTROLS
    fireEvent.click(screen.getByText("APPLICATION CONTROLS"));
    expect(screen.getByText("A. FILE & SESSION")).toBeInTheDocument();
    expect(screen.getByText("Exit Only Mehek")).toBeInTheDocument();

    // Navigate to VOICE & SPEECH (consolidated Voice Setup + Voice & Personality)
    fireEvent.click(screen.getByText("VOICE & SPEECH"));
    expect(screen.getByText("VOICE & PERSONALITY")).toBeInTheDocument();
    expect(screen.getByText("Run Automated Voice Setup")).toBeInTheDocument();
    expect(screen.getByText("Mehek — Soft & Natural")).toBeInTheDocument();
    expect(screen.getByText("Microsoft Zira Desktop")).toBeInTheDocument();

    const previewBtns = screen.getAllByText("Preview");
    fireEvent.click(previewBtns[1]);
    expect(sentCommands).toContainEqual({
      type: "tts_preview",
      voice_id: "sapi5:TTS_MS_EN-US_ZIRA_11.0",
      text: "Hello Somu, I am Mehek. How can I help you today?",
    });

    fireEvent.click(screen.getByText("Select"));
    expect(sentCommands.some((c) => c.type === "tts_config" && c.voice_id === "sapi5:TTS_MS_EN-US_ZIRA_11.0")).toBe(true);

    // Navigate to AI & PROVIDERS and switch Operating Mode to PRIVATE MODE
    fireEvent.click(screen.getByText("AI & PROVIDERS"));
    expect(screen.getByText("INTERNET MODE")).toBeInTheDocument();
    expect(screen.getByText("PRIVATE MODE")).toBeInTheDocument();
    expect(screen.getAllByText("ADAPTIVE MODE").length).toBeGreaterThanOrEqual(1);
    fireEvent.click(screen.getByText("PRIVATE MODE"));
    expect(sentCommands).toContainEqual({ type: "set_operating_mode", mode: "private" });
  });
});
