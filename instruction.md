# Mehek Project Instruction File

## Purpose

This document is the canonical project brief for future chats and AI assistants working on Mehek.

Read this before touching any code. It describes what Mehek is, what has been built, what decisions were made and why, and how future work should fit into the existing system without breaking it.

---

## 1. Project Summary

**Mehek** is a fully local, voice-enabled personal AI assistant built to:

- listen through a microphone
- transcribe speech locally using Faster Whisper
- reason with a local LLM (Ollama + Qwen)
- remember information across sessions using a layered memory system
- respond naturally through speech (Piper TTS) and text
- eventually control the desktop, browser, and vision workflows

The project is being built as a private, local-first companion — not a cloud chatbot, not a generic assistant.

**The long-term goal is something closer to Jarvis: a system that knows you, remembers how you work, can see and control your screen, and executes tasks on your behalf — all locally.**

---

## 2. Current Product Direction

The intended experience per turn:

1. User speaks naturally
2. Utterance detector decides the thought is complete (not just a pause)
3. Faster Whisper transcribes the speech locally
4. Memory manager observes the text, updates profile if needed, stores facts
5. Prompt is built: `[Base rules] → [Profile facts] → [Session summary] → [Memories] → [History] → [User]`
6. Qwen generates a response through Ollama
7. Speech formatter cleans the response for spoken output
8. Piper speaks the answer asynchronously
9. Text is revealed progressively, synced to speech duration
10. Mehek listens again

---

## 3. Architecture

```text
Microphone
    ↓
Faster Whisper (STT)
    ↓
Utterance Detector
    ↓
Orchestrator (core/orchestrator.py)
    │
    ├── Memory Manager
    │     ├── Profile Memory      ← authoritative, locked
    │     ├── Session Summary     ← in-session digest
    │     └── ChromaDB Retrieval  ← long-term vector memory
    │
    ├── Prompt Builder
    │     [Base rules] → [Profile] → [Session] → [Memories] → [History] → [User]
    │
    └── LLM Client (Ollama + Qwen)
    ↓
Speech Formatter
    ↓
Piper TTS
    ↓
Async Playback + Progressive Text Reveal
    ↓
Listens again
```

---

## 4. What Has Already Been Built

### Voice Layer
- microphone recording with configurable silence detection
- utterance completion detection (not just silence — linguistic completeness)
- Faster Whisper transcription (local, no cloud)
- Piper TTS playback (local, no cloud)
- async speech playback with progressive text reveal synced to speech duration
- speech formatter that strips markdown, emojis, symbols before speaking

### Intelligence Layer
- Ollama integration with Qwen 3
- prompt-based assistant personality
- short-term conversation history with configurable trim
- session summary memory refreshed every N turns
- separate system messages for rules, profile, session, and memories

### Memory Layer
- ChromaDB vector memory with metadata-rich records
- structured profile memory with field locking and correction support
- memory extractor that classifies facts by category
- multi-signal retrieval ranking (token overlap, category, confidence, vector distance, recency)
- profile-to-ChromaDB deduplication: profile facts never stored in ChromaDB
- explicit correction path: `force=True` triggered by correction signals in speech
- profile injected as an authoritative block, separate from approximate memories

### Orchestration Layer
- `Mehek` class in `core/orchestrator.py` as the main conversation controller
- `_run_turn()` as the single source of truth for per-turn logic
- `run_once()` and `run_forever()` both use `_run_turn()`
- dynamic user label from profile memory (no hardcoded names anywhere)

---

## 5. File Map — What Each File Does

### `core/orchestrator.py`

The main conversation controller. Contains the `Mehek` class.

Handles:
- `smart_listen()`: continuation loop, utterance detection
- `think()`: builds the full prompt, calls LLM, updates history
- `_run_turn()`: single per-turn logic (listen → remember → think → speak → summary)
- `_safe_speak()`: prepare and play speech with async reveal
- `_reveal_text()`: time-based progressive text reveal
- `_build_system_messages()`: base system prompt (rules and personality only)
- `_refresh_session_summary()`: LLM-generated session digest
- `_user_label()`: reads name/nickname from profile at runtime

**Do not hardcode any user names in this file. All name references go through `_user_label()`.**

### `services/memory/memory_manager.py`

Coordinates all memory layers. The public interface for memory in the orchestrator.

Key methods:
- `observe(text)`: extracts facts, updates profile, stores non-profile facts in ChromaDB
- `recall(query)`: retrieves and ranks relevant memories from ChromaDB
- `get_profile_context()`: returns authoritative profile block for prompt injection
- `build_context(query)`: returns profile + memories as one string (legacy — prefer using `get_profile_context()` and `recall()` separately in the orchestrator)

**Critical design rule:** Profile-category facts (`category="profile"`) are never stored in ChromaDB. Profile memory is the authoritative store. ChromaDB holds everything else.

### `services/memory/profile_memory.py`

Persistent structured user profile with field locking.

Key concepts:
- `AUTHORITATIVE_KEYS`: name, pronunciation, spelling, color, location — locked on first confident write
- `locked=True`: field cannot be overwritten without `force=True`
- `force=True`: the explicit correction path — logs the change
- `to_context()`: returns a formatted string ready for system prompt injection
- Minimum confidence threshold for writing to authoritative keys: 0.75
- Minimum confidence threshold for corrections: 0.90

### `services/memory/memory_extractor.py`

Extracts facts from transcript text and classifies them.

Returns:
- `extract_profile_updates(text)` → `(Dict[str, Any], is_correction: bool)`
- `extract_memory_facts(text)` → `List[MemoryFact]`

**The `is_correction` bool is critical.** If `True`, the orchestrator passes `force=True` to `profile_memory.update()`. Without this, locked facts can never be corrected.

Correction signals it detects: `"actually"`, `"no"`, `"I mean"`, `"not X, Y"`, explicit name changes.

### `services/memory/chroma_store.py`

ChromaDB vector storage and retrieval.

- uses deterministic local embeddings (no OpenAI embedding API)
- persistent storage under `data/memory/`
- metadata-rich records (category, confidence, timestamp, key, value)
- `search(query, limit)` returns results with distance scores
- `list_recent(limit)` for fallback when query is empty

### `services/voice/microphone.py`

Recording and silence detection.

- configurable silence threshold and duration
- configurable max recording time
- saves audio to file for transcription

### `services/voice/speech_to_text.py`

Faster Whisper transcription.

- local model, no cloud
- configurable model size (tiny, base, small, medium, large)

### `services/voice/text_to_speech.py`

Piper TTS audio generation.

- local, no cloud
- generates audio file from clean text
- returns audio bytes and duration estimate

### `services/voice/speaker.py`

Async playback wrapper around the TTS layer.

- `prepare(text)` → `Speech` object with duration
- `play_async(speech)` → `PlaybackHandle`
- `PlaybackHandle.is_done()`, `PlaybackHandle.wait()`

### `services/voice/speech_formatter.py`

Cleans LLM output before it is spoken.

Removes or normalizes:
- markdown (headers, bold, italic, bullets, code blocks)
- emojis
- symbols that sound awkward (→, ←, *, #, |)
- repeated punctuation
- formatting noise

**This runs before ASCII stripping in the orchestrator. It should handle most cleanup. The ASCII fallback in `_prepare_reply_for_speech()` is a safety net for Piper, not the primary cleaning step.**

### `services/voice/utterance_detector.py`

Determines whether the user's thought is complete or Mehek should keep listening.

This exists to prevent premature responses when the user pauses mid-thought. It analyzes:
- grammatical completeness
- sentence-ending punctuation
- dangling conjunctions and incomplete phrases
- question structure

---

## 6. Memory Model — Full Reference

### Layer 1: Profile Memory (most authoritative)

For stable identity facts that must not drift:
- `name`
- `preferred_pronunciation`
- `preferred_spelling`
- `nickname`
- `favorite_color`
- `location`
- `birthday`
- `timezone`
- `preferred_language`

Fields in `AUTHORITATIVE_KEYS` are locked after the first confident write. Low-confidence input cannot overwrite them. Only explicit corrections with `force=True` can override.

### Layer 2: Session Memory

Short-term digest of the current conversation. Refreshed every `SUMMARY_REFRESH_TURNS` (default: 10) turns by asking the LLM to summarize the last 10 history messages. Injected into the prompt after the profile block.

### Layer 3: Vector Memory (ChromaDB)

Long-term storage for everything that is not a stable profile fact:
- `preference`: likes, dislikes, habits
- `project`: what the user is building or working on
- `note`: things explicitly asked to remember
- `general`: facts that do not fit a specific category

Profile-category facts are excluded from ChromaDB to avoid duplication and prompt confusion.

### Prompt Injection Order

```
[System: Base rules and personality]
[System: User Profile — Authoritative Facts]       ← from profile_memory.to_context()
[System: Conversation summary so far]              ← from session_memory.get_summary()
[System: Relevant memories (approximate)]          ← from memory_manager.recall()
[History messages]
[User: current message]
```

The memories message explicitly tells the model: *"if they conflict with the profile, trust the profile."*

---

## 7. Design Principles

### Local First
The assistant works entirely locally. Whisper, Ollama, Piper, ChromaDB — no cloud required for core operation. Future automation and vision layers should also prefer local tools.

### Memory Must Be Reliable
Stable facts do not drift. A locked profile field stays locked until an explicit correction. Low-confidence input or STT noise cannot overwrite a stored name or pronunciation. Corrections are logged so memory history is traceable.

### Voice Must Feel Human
- do not reply too early after a short pause
- do not dump the entire response before speaking it
- do not use emojis in spoken output
- do not use markdown in spoken output
- reveal text progressively while speaking
- address the user by name, but read the name from profile at runtime

### Prompt Discipline Matters
The model must be instructed to:
- use stored facts exactly as written
- avoid guessing names from noisy transcripts
- avoid inventing personal details
- defer to profile facts over retrieved memories when they conflict
- address the user by the stored name, not a guess

### Model-Agnostic Memory
The memory system (profile, ChromaDB, session summary) is independent of the LLM. If Qwen is replaced with Nemotron, GPT, or any future model, all memories survive. This is intentional — the assistant's personality and knowledge should outlast any specific model version.

---

## 8. What to Preserve When Updating Code

Do not remove or break:
- local-only operation
- memory persistence (profile JSON, ChromaDB)
- current text reveal flow and async playback structure
- session summary logic
- profile memory priority and field locking
- utterance detector integration in `smart_listen()`
- the `(updates, is_correction)` tuple return from `extract_profile_updates()`
- the correction path (`force=True`) in `memory_manager.observe()`
- the prompt injection order: base → profile → session → memories → history → user
- dynamic user label via `_user_label()` — never hardcode a name

---

## 10. Coding Style

When making changes:
- clean, readable Python — no clever one-liners that obscure intent
- explicit function boundaries — each function does one thing
- stable defaults — do not change default values without a reason
- no unnecessary abstraction — add layers only when they solve a real problem
- no feature drift — changes should serve the current phase goal
- test isolation — changes to one layer should not require changes to others

---

## 11. Future Roadmap

### Phase 1 — Stability (current)
- finalize memory extraction accuracy
- stabilize profile locking and correction thresholds
- refine utterance completion detection
- improve pause handling
- improve speech quality and formatting

### Phase 2 — Natural Interaction
- wake word detection (Picovoice Porcupine or Whisper streaming)
- streaming LLM responses for lower perceived latency
- barge-in and interruption handling
- more human-like speech timing

### Phase 3 — Desktop and Browser Automation
- browser control via Playwright (open URLs, fill forms, read content)
- desktop control via PyAutoGUI (mouse, keyboard, window management)
- application launching via subprocess or platform APIs
- command-driven workflow execution from voice

### Phase 4 — Vision
- screenshot capture on demand or on trigger
- OCR via Tesseract for reading on-screen text
- image analysis for screen understanding
- screen-aware LLM responses

### Phase 5 — Advanced Intelligence (Jarvis-level)
- knowledge graph style memory (entities with typed relationships, not just vectors)
- workflow learning (Mehek observes how you work and anticipates actions)
- multi-step autonomous task planning and execution
- long-term personalization across domains (work, hobbies, health, projects)
- multi-agent orchestration (specialized agents for memory, automation, vision)

---

## 12. For the Next AI Reading This

If you are continuing this project in a new conversation:

- treat this document as the baseline context
- read the actual code files before proposing changes
- the memory system has a specific design — do not flatten it or add shortcuts
- the correction path (`is_correction` → `force=True`) must be preserved end-to-end
- profile facts must never be stored in ChromaDB
- prompt injection order is deliberate — base → profile → session → memories → history → user
- `_user_label()` is the only place user names should be read from — never hardcode
- preserve async playback and progressive text reveal — they are core to the voice feel
- ask for the relevant file before changing it — do not guess at implementations

---

## 13. Project Identity

| Attribute | Value |
|-----------|-------|
| Name | Mehek |
| Type | Local voice assistant |
| Style | Personal, warm, intelligent, private, local-first |
| Current stack | Whisper + Ollama/Qwen + ChromaDB + Piper |
| Long-term goal | A practical desktop companion with memory, voice, automation, and vision |
| Author | Somnath Banerjee |
| Organization | Openroot Systems |
| License | MIT |
