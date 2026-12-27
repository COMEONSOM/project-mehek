# Mehek

> An adaptive, voice-controlled, multi-engine Personal Desktop AI Assistant powered by a deterministic fast-path engine, Google Gemini Cloud, and an optional local AI fallback.

---

## Architecture Overview

Mehek uses a **Three-Level Adaptive Intelligence Architecture**:

1. **Level 1 — Deterministic Command Engine (`services/automation/fast_commands.py`)**: Instant, zero-AI, zero-cost execution for predictable desktop, website, Chrome profile, system-info, volume, and approved custom workflow commands.
2. **Level 2 — Google Gemini Cloud (`services/ai/llm.py`, `services/ai/provider.py`)**: Primary AI reasoning and native Function Calling for complex, multi-step, or unfamiliar requests, protected by `UsageBudgetTracker` (`services/ai/budget.py`).
3. **Level 3 — Optional Local AI Fallback (`LocalAIProvider`)**: Secondary fallback (Ollama HTTP adapter when `LOCAL_FALLBACK_ENABLED=true` and an installed model exists) if Gemini is unavailable or the daily budget is reached. All providers share the same validated `CommandRegistry`.

```text
User Input (Voice / Terminal)
    ↓
Level 1: FastCommandMatcher (exact / regex / profile / custom workflows)
    ├── Match → CommandRegistry → Immediate Confirmation (0 API calls)
    └── Unmatched
            ↓
        AIProviderManager (Zero-Cost Budget Guard)
            ├── Level 2: Gemini Cloud (Function Calling / Reasoning)
            └── Level 3: Optional Local AI Fallback (if enabled & available)
                    ↓
                CommandRegistry (Validation + Confirmation Gates)
    ↓
Behavioural Capture Engine (SQLite) → Quantitative Analytics → Controlled Proposals
```

---

## Environment Configuration

Copy `.env.example` to `.env` and configure your settings:

```env
# Google Gemini Cloud (Level 2 Primary)
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=gemini-3.8-flash
GEMINI_TEMPERATURE=0.4
GEMINI_MAX_OUTPUT_TOKENS=1200
GEMINI_TIMEOUT_SECONDS=30
GEMINI_MAX_RETRIES=2

# Multi-Engine AI & Zero-Cost Budget Protection
AI_PRIMARY_PROVIDER=gemini
AI_FALLBACK_PROVIDER=ollama
LOCAL_FALLBACK_ENABLED=false
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=

GEMINI_ENABLED=true
GEMINI_FREE_TIER_ONLY=true
GEMINI_DAILY_REQUEST_LIMIT=250
GEMINI_USAGE_FILE=data/behaviour/usage_budget.json

# Assistant & Privacy Behaviour
MEHEK_WAKE_WORD=hey mehek
MEHEK_VOICE_MODE=true
MEHEK_CONFIRM_RISKY=true
MEHEK_ACTION_TIMEOUT_SECONDS=15
MEHEK_BEHAVIOUR_DB=data/behaviour/behaviour.db
MEHEK_BEHAVIOUR_RETENTION_DAYS=90
MEHEK_STORE_RAW_TRANSCRIPTS=false
```

- **Security:** `.env` is excluded via `.gitignore`. Never commit API keys or expose them in frontend/public configs.
- **Zero-Cost Protection:** `UsageBudgetTracker` enforces `GEMINI_DAILY_REQUEST_LIMIT`, tracks daily token/request counts, and never initiates paid upgrades. Set `GEMINI_ENABLED=false` to run offline using only Level 1 deterministic commands (and Level 3 local fallback if enabled).

---

## Key Capabilities & System Actions

All actions are registered in `services/automation/commands.py` and executed through validated, deterministic controllers (never arbitrary AI-generated shell commands).

### Browser & Chrome Profile Management
- **Supported Websites (`services/automation/browser_controller.py`)**: Google Search, YouTube, WhatsApp Web, Instagram, Facebook, Gmail, Google Drive, Google Maps, LinkedIn, GitHub, and Google AI Studio, plus URL-encoded Google & YouTube searches.
- **Multi-Profile Chrome Support (`services/automation/chrome_profiles.py`)**:
  - Reads non-sensitive profile metadata (`Local State` `info_cache` display names and directories) without ever accessing passwords, cookies, or credential databases.
  - Supports human-friendly aliases (`Personal`, `Work`, `University`, `Openroot`, etc.) and website-to-profile mappings in `data/personalization/browser_profiles.json`.
  - Supports profile-aware commands such as `"Open WhatsApp using Personal profile"` or `"Search Google for MBA Finance using University profile"`. If multiple profiles exist without a default, Mehek asks you to choose rather than guessing.

### Windows OS, File & Controlled Shell Automation
- **Application Launching (`services/automation/desktop.py`)**: Chrome, Edge, VS Code, File Explorer, Notepad, Paint, Calculator, Task Manager, Control Panel, Windows Settings, Windows Terminal, PowerShell, Command Prompt, Snipping Tool, and Start Menu shortcuts.
- **System Info & Control (`services/automation/windows_controller.py`)**: Date/time, battery status, RAM usage, CPU info, disk space, network connectivity, running/installed apps, volume/mute, WMI brightness, wallpaper change (**confirmed**), and workstation lock (**confirmed**).
- **File Management (`services/automation/file_manager.py`)**: Search files/PDFs, recent files, create folders, copy/rename/move files (**confirmed**), organize folders, ZIP extraction (with zip-slip path traversal guard), and SHA-256 duplicate detection.
- **Controlled Shell Diagnostics (`services/automation/shell_controller.py`)**: Risk-classified (`LOW` / `MEDIUM` / `HIGH`) execution with timeouts and output limits, supporting read-only presets (`python_version`, `node_version`, `pip_list`, `git_status`, `pytest`) and log inspection. High-risk commands are never executed automatically.

### Voice & Offline Speech Recognition
- **Offline STT (`services/voice/speech_to_text.py`)**: Uses Faster-Whisper for offline speech recognition. English is supported offline with high accuracy; Bengali (`bn`) is supported offline via multilingual Whisper (higher-capacity Whisper models improve Bengali accuracy). Unsupported languages report their limitation rather than silently calling a cloud STT API.
- **Future Real-Time Voice (`services/voice/live_interface.py`)**: Modular `VoiceInputPort`, `VoiceOutputPort`, and `GeminiLiveSessionInterface` prepared for Electron + React and Gemini Live API integration.

---

## Behavioural Capture, Analytics & Personalization

1. **Behavioural Capture Engine (`services/behaviour/capture.py`)**:
   - Stores normalized intents, command signatures, executed actions, `execution_source` (`deterministic_fast_path`, `gemini_tool`, `gemini_chat`, `ollama`), `fallback_used` events, latency, corrections, and explicit vs. inferred preferences in SQLite (`data/behaviour/behaviour.db`).
   - **Privacy:** Raw transcripts are not stored by default (`MEHEK_STORE_RAW_TRANSCRIPTS=false`), sensitive tokens are redacted, and expired records can be purged via `purge_expired()`.
2. **Quantitative Analytics (`services/behaviour/analytics.py`)**:
   - Computes Task Success Rate, First Attempt Success Rate, User Correction Rate, Command Frequency, Repeated Workflow Frequency, Average & Median Response Time, Action Failure Rate, Workflow Reuse Rate, Fast-Path Rate, and Fallback Event Count.
3. **Continuous Personalization (`services/behaviour/personalization.py`)**:
   - Generates structured improvement proposals (`data/personalization/improvement_proposals.json`) for repeated workflows, custom natural-language workflows (`propose_custom_workflow`), command aliases, prompt refinements, and slow paths.
   - All impactful proposals require explicit user approval before activation.

---

## Running & Testing

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run in Terminal Mode (no microphone required)

```bash
python app.py --text
```

Available terminal management commands:
- `/analytics` — Show quantitative behavioural metrics
- `/analyze` — Run improvement proposal analysis cycle
- `/proposals` — List pending improvement proposals
- `/approve <id>` / `/reject <id>` — Approve or reject a proposal
- `/actions` — List registered system actions
- `/budget` — Show daily Gemini API request & token budget usage

### Run in Voice Mode (CLI)

```bash
python app.py
```

### Run Electron + React Desktop Application

```bash
cd desktop
npm install
npm run build
npm start
```

### Build Windows Installer (`.exe` with Desktop Shortcut)

```bash
cd desktop
npm run dist:win
```

Installer output: `desktop/release/Only Mehek Setup.exe`

### Official Branding Assets

- Original permanent source icon (never overwrite or modify): `desktop/assets/branding/only-mehek-original.png`
- Generated Windows & UI variants (`mehek-icon.ico`, `mehek-icon-512.png`, `mehek-icon-256.png`, `mehek-icon-128.png`, `mehek-icon-64.png`, `mehek-icon-32.png`) are stored alongside it in `desktop/assets/branding/` and referenced by Electron, `electron-builder`, and the React UI.

### Run Automated Tests

```bash
# Python backend & voice suite
pytest -v

# Desktop React/TypeScript suite
cd desktop
npm test
```

Current test suite (`tests/`):
- `tests/test_fast_command_execution.py` — Deterministic fast-path routing, URL encoding, ambiguity fallback, confirmation gates, and source analytics
- `tests/test_master_upgrade.py` — Chrome profiles, supported websites, Windows OS controls, file/ZIP safety, shell risk classification, budget guard, local fallback, custom workflows, and offline STT language assessment
- `tests/test_mehek_migration.py` — Cloud-only/no-Ollama verification, Gemini config & offline error handling, registry validation, single-turn vs. follow-up reasoning, and behavioural analytics

#to run Text Mode:
.venv\Scripts\python.exe app.py --text

#to run Voice Mode:
.venv\Scripts\python.exe app.py