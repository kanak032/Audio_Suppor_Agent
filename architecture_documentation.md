# Audio Customer Support Agent - Architecture Documentation

## Overview
This document describes the architecture of the Audio Customer Support Agent, including the Mid-Session "Transcript Enhancement" features.

## Architecture Diagram

```mermaid
graph TD
    subgraph Frontend [Client UI]
        UI[Streamlit App]
        Mic[sounddevice recorder / file upload]
    end

    subgraph API [FastAPI Server]
        AudioEndpoint[POST /chat/audio]
        TextEndpoint[POST /chat/text]
        DebugSTT[POST /debug/stt]
        DebugTTS[GET /chat/audio/{text}]
    end

    subgraph Pipeline [AudioSupportPipeline]
        STT[STT Service: Groq Whisper / local Whisper]
        Agent[LLM Agent: Groq Llama 3.1 8B + memory]
        TTS[TTS Service: Edge TTS]
    end

    subgraph Storage [Vector Database]
        Chroma[ChromaDB — 16 customer support docs]
    end

    Mic -- "Audio File (WAV)" --> AudioEndpoint

    AudioEndpoint -- "Audio Bytes" --> Pipeline
    Pipeline -- "1. Transcribe" --> STT
    STT -- "User Text" --> Pipeline

    Pipeline -- "2. Process Query" --> Agent
    Agent -- "Similarity Search" --> Chroma
    Chroma -- "Top 3 Relevant Docs" --> Agent
    Agent -- "Text Response" --> Pipeline

    Pipeline -- "3. Synthesize Speech" --> TTS
    TTS -- "MP3 Audio Bytes" --> Pipeline

    Pipeline -- "Tuple[bytes, TranscriptData, int]" --> AudioEndpoint
    AudioEndpoint -- "EnhancedAudioResponse JSON" --> UI

    TextEndpoint -- "Text" --> Agent
    Agent -- "EnhancedTextResponse JSON" --> UI

    DebugSTT -- "Audio Bytes" --> STT
    STT -- "Transcription JSON" --> DebugSTT

    DebugTTS -- "Text" --> TTS
    TTS -- "Raw MP3 bytes" --> DebugTTS
```

## Component Breakdown

### 1. Client Interface (Streamlit)
- Records audio via `sounddevice` or accepts file uploads (WAV, MP3, OGG, FLAC).
- Sends audio to `/chat/audio` and text to `/chat/text`.
- Parses the JSON response to display the audio player, conversation transcript, and per-stage timing (STT / LLM / TTS ms).

### 2. API Server (FastAPI)
- Single `app` instance with `lifespan` context manager for startup/shutdown.
- All endpoints return structured JSON (no raw binary responses except the `/chat/audio/{text}` debug endpoint).
- `/chat/audio` → `EnhancedAudioResponse` (base64 audio + transcript + timing)
- `/chat/text` → `EnhancedTextResponse` (response text + timing)
- `/debug/stt` → raw transcription JSON (individual component test)
- `/chat/audio/{text}` → raw MP3 bytes (individual TTS test)
- Error responses on `/chat/audio` return `success: false` with null transcript fields instead of raising HTTP 500, matching the mid-session error format.

### 3. Orchestration Pipeline (`AudioSupportPipeline`)
- Coordinates the STT → LLM → TTS flow.
- `process_audio_with_transcript()` measures per-stage latency and returns a typed `Tuple[bytes, TranscriptData, int]`.
- `process_text_with_timing()` handles text-only queries and returns `Tuple[str, int]`.
- `health_check()` reports readiness of all three components.

### 4. `TranscriptData` Dataclass
Strongly-typed output of the pipeline's STT and LLM phases:

```python
@dataclass
class TranscriptData:
    user_input: str
    agent_response: str
    stt_time_ms: int = 0
    llm_time_ms: int = 0
    tts_time_ms: int = 0
```

Timing fields are first-class dataclass fields (not dynamic attributes), so they serialize correctly through the Pydantic `TranscriptData` model in the API layer.

### 5. Speech-to-Text (STT)
- Primary: **Groq Whisper API** (`whisper-large-v3-turbo`) — fast cloud inference, reuses the Groq API key already used for the LLM.
- Fallback 1: **Local OpenAI Whisper** (`base` model) — fully offline, no API key needed.
- Fallback 2: **SpeechRecognition** (Google free API) — last resort if Whisper is not installed.

### 6. LLM & RAG
- Uses **LangChain LCEL** with **Groq (Llama 3.1 8B Instant)** for fast, free-tier inference.
- Falls back to OpenAI GPT-3.5-turbo or Google Gemini if a corresponding API key is set.
- Falls back to direct RAG mode (no LLM summarization) if no API key is available.
- **ChromaDB** stores 16 customer support documents with `sentence-transformers` embeddings (`all-MiniLM-L6-v2`).
- `_rag_search()` queries the top 3 most relevant documents and filters by distance threshold (`< 1.5`).
- **Conversational memory**: the last 3 dialogue turns (6 messages) are included in every prompt, enabling multi-turn follow-up questions.

### 7. Text-to-Speech (TTS)
- Primary: **Edge TTS** (`en-US-AriaNeural`) — free Microsoft neural voices, no API key required.
- Fallback: **gTTS** — if `edge-tts` is not installed.

---

## Mid-Session Requirement Implementation (Transcript Enhancement)

The mid-session requirement was integrated without disrupting the existing pipeline:

| Change | Location | Detail |
|--------|----------|--------|
| `TranscriptData` dataclass | `src/pipeline.py` | Added `stt_time_ms`, `llm_time_ms`, `tts_time_ms` as proper fields |
| `process_audio_with_transcript()` | `src/pipeline.py` | Wraps STT → LLM → TTS, returns `Tuple[bytes, TranscriptData, int]` |
| `process_text_with_timing()` | `src/pipeline.py` | Text-only path, returns `Tuple[str, int]` |
| `EnhancedAudioResponse` | `src/api/server.py` | JSON model: base64 audio + typed transcript + total timing |
| `EnhancedTextResponse` | `src/api/server.py` | JSON model: response text + total timing |
| Error response format | `src/api/server.py` | `/chat/audio` returns `success: false` with null transcript on failure |
| Streamlit transcript display | `streamlit_app.py` | Parses JSON, shows transcript and per-stage timing from response fields |
