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

Phase 1: Project Foundation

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
