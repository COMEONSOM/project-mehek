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
    expect(screen.getByText("Open Chrome")).toBeInTheDocument();

    act(() => {
      eventListener?.({ type: "assistant_response", id: "r1", text: "Opened Chrome.", mode: "text" });
      eventListener?.({ type: "assistant_response", id: "r1", text: "Opened Chrome.", mode: "text" });
    });
    expect(screen.getAllByText("Opened Chrome.")).toHaveLength(1);

    // Switch to Voice Mode — conversation history stays visible
    fireEvent.click(screen.getByText("[ VOICE MODE ]"));
    expect(screen.getByTestId("voice-panel")).toBeInTheDocument();
    expect(screen.getByText("Open Chrome")).toBeInTheDocument();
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
});
