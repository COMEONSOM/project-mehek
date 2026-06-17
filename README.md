# Mehek

> A fully local, voice-enabled personal AI assistant designed to understand its user, retain context across sessions, and grow into an intelligent desktop companion.

---

## Overview

Mehek is a local-first assistant project built around natural voice interaction, persistent layered memory, and an extensible orchestration layer designed to grow into a full desktop automation and vision system.

The project is intentionally designed to stay usable on local hardware, avoid cloud dependency for core operation, and feel like a companion rather than a generic chatbot.

The current direction delivers:

- voice-based conversations with natural pause handling
- local speech recognition via Faster Whisper
- local LLM reasoning via Ollama and Qwen
- persistent layered memory with profile locking and correction handling
- profile-aware, context-grounded responses
- clean speech output via Piper TTS with progressive text reveal
- a foundation for future desktop automation, browser control, and vision

---

## Architecture

```text
Microphone
    ↓
Faster Whisper (STT)
    ↓
Utterance Detector (pause & completion analysis)
    ↓
Orchestrator (core/orchestrator.py)
    ↓
Memory Manager
    ├── Profile Memory      ← authoritative, locked, correctable
    ├── Session Summary     ← short-term conversation digest
    └── ChromaDB Retrieval  ← long-term vector memory, ranked
    ↓
Prompt Builder
    [Base rules] → [Profile facts] → [Session summary] → [Memories] → [History] → [User]
    ↓
Ollama + Qwen 3
    ↓
Speech Formatter (clean output for voice)
    ↓
Piper TTS
    ↓
Async Playback + Progressive Text Reveal
    ↓
Listens again
```

### Memory Layer Design

Mehek uses a three-layer memory model. Each layer has a distinct role and authority level:

| Layer | File | Authority | Persistence | Purpose |
|-------|------|-----------|-------------|---------|
| Profile Memory | `profile_memory.py` | Highest — locked facts | Permanent JSON | Name, pronunciation, color, location, stable identity facts |
| Session Memory | `session_memory.py` | Medium | In-session | Short digest of current conversation |
| Vector Memory | `chroma_store.py` | Lowest — approximate | Persistent ChromaDB | Long-term facts, preferences, notes, projects |

**Key design rule:** Profile facts are never stored in ChromaDB. Profile memory is the authoritative source. ChromaDB holds everything else. The prompt always shows profile first, memories second, with an explicit instruction to trust profile over memory on conflict.

---

## Current State

### Completed

- Microphone recording pipeline with silence detection
- Faster Whisper speech-to-text integration
- Utterance completion detection for natural pause handling
- Ollama-based local LLM integration (Qwen 3)
- Session history with configurable trim
- Session summary memory (refreshed every N turns)
- Structured profile memory with field locking and correction support
- Memory extraction and fact classification
- ChromaDB long-term vector memory
- Multi-signal retrieval ranking (overlap, category, confidence, recency, vector distance)
- Profile-to-memory deduplication in context builder
- Correctable locked facts via explicit `force=True` path
- Separate authoritative prompt injection: profile → session → memories
- Speech formatting for clean TTS output
- Piper-based local text-to-speech
- Async speech playback with progressive text reveal synced to speech duration
- Dynamic user label from profile (no hardcoded names)
- Per-turn loop extracted to `_run_turn()` for clean reuse

### In Progress

- More accurate memory extraction from natural speech
- Better profile locking and correction confidence thresholds
- Improved utterance completion detection for longer pauses
- Interruption handling while speaking
- More natural conversation pacing

### Planned — Phase 2

- Wake word detection
- Streaming LLM responses
- More human-like speech timing
- Interruption and barge-in handling

### Planned — Phase 3

- Browser automation via Playwright
- Desktop automation via PyAutoGUI
- Application launching and window control

### Planned — Phase 4

- Screenshot analysis
- OCR via Tesseract
- Screen-aware responses and context

### Planned — Phase 5 (Jarvis-level)

- Knowledge graph style memory
- Workflow learning and task planning
- Multi-step autonomous execution
- Long-term personalization across topics and habits
- Multi-agent orchestration

---

## Project Structure

```text
project-mehek/

├── core/
│   ├── orchestrator.py          ← main conversation controller (Mehek class)
│   ├── assistant.py
│   ├── conversation_manager.py
│   └── context_manager.py
│
├── services/
│   ├── ai/
│   │   └── llm.py               ← Ollama client wrapper
│   ├── automation/              ← future: Playwright, PyAutoGUI
│   ├── memory/
│   │   ├── memory_manager.py    ← coordinates all memory layers
│   │   ├── profile_memory.py    ← structured, locked profile facts
│   │   ├── memory_extractor.py  ← extracts facts from transcripts
│   │   ├── session_memory.py    ← short-term session digest
│   │   └── chroma_store.py      ← ChromaDB vector storage and retrieval
│   ├── vision/                  ← future: screenshot, OCR
│   └── voice/
│       ├── microphone.py        ← recording and silence detection
│       ├── speech_to_text.py    ← Faster Whisper transcription
│       ├── text_to_speech.py    ← Piper TTS generation
│       ├── speaker.py           ← async playback wrapper
│       ├── speech_formatter.py  ← cleans output before speaking
│       └── utterance_detector.py ← detects if user is done speaking
│
├── scripts/                     ← dev and test scripts
├── data/
│   ├── recordings/
│   ├── screenshots/
│   ├── memory/                  ← profile.json, ChromaDB files
│   └── logs/
├── models/
│   ├── whisper/
│   └── tts/
├── requirements.txt
├── .env
└── README.md
```

---

## Technology Stack

| Layer | Technology |
|-------|-----------|
| Speech-to-text | Faster Whisper |
| LLM reasoning | Ollama + Qwen 3 |
| Vector memory | ChromaDB |
| Profile memory | Custom JSON with field locking |
| Text-to-speech | Piper TTS |
| Future: browser | Playwright |
| Future: desktop | PyAutoGUI, PyGetWindow |
| Future: vision | Pillow, Tesseract OCR |

---

## Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd project-mehek
```

### 2. Create a virtual environment

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Playwright (optional — browser automation)

```bash
python -m playwright install chromium
```

### 5. Install and configure Ollama

Download and install Ollama from [ollama.com](https://ollama.com), then:

```bash
ollama --version
ollama pull qwen3:8b
```

### 6. Configure environment

Create a `.env` file:

```env
OLLAMA_MODEL=
OLLAMA_TEMPERATURE=
OLLAMA_CONTEXT=
```

### 7. Run

```bash
python app.py
```

---

## Memory Behavior Reference

### How stable facts work

When the user says:

- `"My name is Somu."` → stored in profile, locked
- `"Pronounce it So-mu."` → stored as `preferred_pronunciation`, locked
- `"My favorite color is blue."` → stored in profile, locked

These facts are locked after the first confident write. They will not be overwritten by low-confidence or ambiguous input.

### How corrections work

When the user says `"Actually, call me Somnath"` — the memory extractor detects the correction signal (`actually`, `no`, `I mean`, etc.) and triggers `force=True`, which overrides the locked value. The correction is logged and the new value is locked in its place.

### How the prompt sees memory

The model always receives memory in this order:

```
[Authoritative profile block]   ← trusted, permanent
[Session summary]               ← recent conversation digest
[Relevant memories]             ← retrieved, approximate
```

An explicit instruction in the memories block tells the model to defer to the profile if there is a conflict. Profile facts and memory facts are never mixed into one block.

### Known STT edge cases

- `"Somu"` may be transcribed as `"Sumu"`, `"Soma"`, or `"So-mu"` by Whisper
- `"mic"` may be transcribed as `"Mike"`
- The system prompt tells the model to prefer the stored profile name over noisy transcripts
- Corrections should be explicit (`"No, my name is..."`) for the correction path to trigger reliably

---

## Conversation Behavior Goals

Mehek is shaped to:

- respond warmly and naturally, not like a generic assistant
- keep replies to one to three sentences unless more is requested
- respect stored profile facts exactly as written
- address the user by their stored name (read from profile at runtime)
- handle natural pauses without cutting the user off mid-thought
- not use emojis or markdown in spoken output
- reveal text progressively while speaking, not all at once

---

## Roadmap to Jarvis-Level

The project is designed to grow through five phases. Each phase builds on the previous without breaking the voice pipeline.

### Phase 1 — Stability (current)

- voice pipeline stabilization
- reliable profile memory with locking and corrections
- more accurate memory extraction from speech
- stronger prompt discipline
- natural utterance completion detection
- cleaner speech output

### Phase 2 — Interaction

- wake word detection (no manual trigger needed)
- streaming LLM responses for lower perceived latency
- interruption and barge-in handling
- more human-like speech timing and rhythm

### Phase 3 — Automation

- browser control via Playwright (open tabs, fill forms, read pages)
- desktop control via PyAutoGUI (mouse, keyboard, window management)
- application launching
- command-driven workflow execution

### Phase 4 — Vision

- screenshot capture and analysis
- OCR for reading on-screen text
- screen-aware responses (Mehek knows what is visible)
- visual task understanding

### Phase 5 — Advanced Intelligence

- knowledge graph style memory (facts with relationships, not just vectors)
- workflow learning (remembers how you work, not just what you say)
- multi-step task planning and autonomous execution
- long-term personalization across topics, habits, and preferences
- multi-agent orchestration for complex tasks

---

## Development Notes

The project is being refined in these active areas:

- utterance detection and pause handling
- speech output quality for edge cases
- structured profile memory and correction confidence
- retrieval ranking and context deduplication
- response style consistency
- local-only operation

Keep all changes compatible with the existing voice pipeline. Test changes to one layer without breaking adjacent layers. The voice pipeline is the core user experience — stability there takes priority over new features.

---

## License

MIT License — Openroot Systems

## Author

Somnath Banerjee
