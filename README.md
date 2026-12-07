# Multi-Agent Accent Detection System

An Agentic AI application that processes English speech, extracts evidence,
classifies the most likely accent, validates the prediction, and generates
an explainable report.

## Agents

1. Media / Video Processing Agent
2. Transcription / Speech-to-Text Agent
3. Linguistic and Speech Evidence Analysis Agent
4. Accent Classification Agent
5. Critic / Validation Agent
6. Reporting Agent

## Current Phase

Phase 8: LangGraph Integration

## Agent 4 Classification

- Uses the local `accent_ecapa_model` CommonAccent ECAPA-TDNN checkpoint.
- Supports the labels in that model's label encoder; model label spellings are
  preserved as supplied.
- Returns ranked raw cosine-similarity scores. These are not probabilities or
  calibrated confidence values.
- Close top scores or disagreement between speech chunks are reported as
  ambiguous rather than converted into a confident accent label.
- No held-out evaluation or calibration data is included, so macro F1,
  per-class recall, and calibration are not claimed. The model license must be
  verified from its upstream model card before redistribution.

Run Agents 1-6 for the local Harvard sample, an optional local audio file,
and/or a public YouTube URL:

```powershell
# Runs the bundled data\test_samples\harvard.wav
.\venv\Scripts\python.exe demo_agent_outputs.py

# Runs Harvard plus the actual YouTube URL you paste at the prompt
$youtubeUrl = Read-Host "Paste the actual, publicly accessible YouTube URL"
.\venv\Scripts\python.exe demo_agent_outputs.py --url $youtubeUrl --use-gemini

# Optional: include another real local file as well
.\venv\Scripts\python.exe demo_agent_outputs.py --file "D:\audio\your-file.wav" --url $youtubeUrl --use-gemini
```

The command prints structured JSON from each agent and a readable Agent 6
report. Agent 6 uses Agent 5's validated decision, lists existing evidence
references and limitations, and does not create new evidence. `--use-gemini`
opts in to sending transcript and validation evidence to the configured Gemini
API for Agent 3 analysis and Agent 5 review. Gemini's Agent 6 wording is shown
as advisory; deterministic validation and reporting remain authoritative.
Configure `GEMINI_API_KEY` in `.env` to enable it.
The bundled Harvard sample runs by default; `--file` is only for an additional
existing local file. The CLI rejects obvious example URL placeholders before
starting the agents.

## LangGraph and Streamlit

The LangGraph workflow runs Agents 1-6 in order. When Agent 5 requests
reanalysis, the graph retries the full pipeline at most once before producing
the final report. Structured lifecycle events are written to
`logs/application.log`.

Start the Streamlit interface from the project directory:

```powershell
.\venv\Scripts\python.exe -m streamlit run app\ui\streamlit_app.py
```

Choose a WAV, MP3, or MP4 upload, or enter a publicly accessible YouTube URL,
to view processing status, validated results, evidence, alternatives, and
limitations. URL input currently supports YouTube only. The UI offers JSON
and readable-text report downloads. Gemini use is an explicit opt-in checkbox;
when enabled, transcript text and analysis evidence are sent to the configured
API.

## Initial Scope

- Local WAV, MP3, and MP4 inputs
- English speech
- One primary speaker per analysis
- Structured communication between agents
- LangGraph orchestration added after individual agents are tested

## Standard Internal Audio Format

- WAV
- 16 kHz
- Mono
- 16-bit PCM

## Project Structure

- `src/agents`: Agent orchestration logic
- `src/schemas`: Pydantic input and output schemas
- `src/services`: Tools and model integrations
- `src/workflow`: LangGraph workflow
- `src/config`: Application configuration
- `src/utils`: Shared utilities
- `src/experiments`: Dataset and model experiments
- `tests`: Unit and integration tests
- `data/jobs`: Isolated runtime job directories
- `data/test_samples`: Local test media
- `models`: Model artifacts
- `reports`: Generated reports
- `logs`: Application logs
- `docs`: Project documentation
