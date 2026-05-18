# Audio Customer Support Agent

A modular audio-based customer support agent that uses Speech-to-Text (STT), Large Language Model (LLM) with Retrieval-Augmented Generation (RAG), and Text-to-Speech (TTS) technologies.

## Architecture

### Pipeline Flow
```
Audio Input → STT (Whisper) → LLM Agent (Groq + ChromaDB RAG) → TTS (Edge TTS) → Audio Output
```

### Architecture Diagram
```
┌──────────────────────────────────────────────────────────────────┐
│                    FastAPI Server (:8000)                         │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │                  AudioSupportPipeline                      │  │
│  │                                                            │  │
│  │   ┌─────────┐    ┌──────────────────┐    ┌─────────┐      │  │
│  │   │   STT   │    │   LLM Agent      │    │   TTS   │      │  │
│  │   │ Whisper │───▶│  (Groq LLM +     │───▶│Edge TTS │      │  │
│  │   │ (local) │    │   RAG Search)    │    │ (free)  │      │  │
│  │   └─────────┘    └────────┬─────────┘    └─────────┘      │  │
│  │                           │                                │  │
│  │                  ┌────────▼─────────┐                      │  │
│  │                  │    ChromaDB      │                      │  │
│  │                  │  (Vector Store)  │                      │  │
│  │                  │  16 Customer     │                      │  │
│  │                  │  Support Docs    │                      │  │
│  │                  └──────────────────┘                      │  │
│  └────────────────────────────────────────────────────────────┘  │
│                                                                  │
│  Endpoints:                                                      │
│    POST /chat/text   - Text chat (LLM + RAG)                    │
│    POST /chat/audio  - Full pipeline (STT → LLM → TTS)         │
│    GET  /health      - Component health monitoring               │
│    POST /debug/stt   - Test STT independently                   │
│    GET  /chat/audio/{text} - Test TTS independently             │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│               Streamlit Testing UI (:8501)                       │
│                                                                  │
│   Tab 1: Text Chat     - Test LLM + RAG responses              │
│   Tab 2: Audio Chat    - Record/upload audio, get audio reply   │
│   Tab 3: Health Monitor - Real-time component status            │
│   Tab 4: Documentation  - Built-in help                         │
└──────────────────────────────────────────────────────────────────┘
```

### Component Details

| Component | Technology | Type | Cost |
|-----------|-----------|------|------|
| **STT** | OpenAI Whisper (`base` model) | Local pretrained model | Free |
| **LLM** | Groq (Llama 3.1 8B Instant) | Cloud API | Free tier |
| **RAG** | ChromaDB + sentence-transformers | Local vector store | Free |
| **TTS** | Edge TTS (en-US-AriaNeural) | Cloud service | Free |
| **API** | FastAPI + Uvicorn | REST framework | Free |
| **UI** | Streamlit | Web interface | Free |

## Setup Instructions

### Prerequisites
- Python 3.9+ installed
- A Groq API key (free at https://console.groq.com/) — or any other supported LLM key

### 1. Install Dependencies

```bash
cd audio_support_agent

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install all dependencies
pip install fastapi uvicorn langchain langchain-community langchain-groq chromadb sentence-transformers edge-tts python-dotenv pydantic pydantic-settings httpx python-multipart aiofiles openai-whisper streamlit requests numpy
```

### 2. Configure Environment

> **⚠️ Evaluator Note regarding `.env`:** 
> While it is standard security practice to never commit or share a `.env` file containing API keys, **I have intentionally included the `.env` file in this submission.** 
> It contains a free-tier Groq API key (`GROQ_API_KEY`) so that you can run and evaluate this project immediately "out-of-the-box" without needing to spend time provisioning your own keys. I will revoke this free-tier key after the evaluation period concludes.

If you wish to use your own keys, you can simply overwrite the values in the `.env` file.

### 3. Run the Application

**Terminal 1 — Start API Server:**
```bash
python -m src.api.server
```

**Terminal 2 — Launch Testing UI:**
```bash
streamlit run streamlit_app.py
```
or 
```bash
python -m streamlit run streamlit_app.py
```
### 4. Verify Everything Works

- Open http://localhost:8000/health — all components should show `ready`
- Open http://localhost:8000/docs — interactive API documentation
- Open http://localhost:8501 — Streamlit testing interface

## Implementation Summary

### Phase 1: RAG Search (`src/llm/agent.py`)
- Implemented `_rag_search()` using ChromaDB `collection.query()`
- Retrieves top 3 most relevant documents from 16 customer support docs
- Results formatted with titles, categories, and relevance scores
- Relevance filtering (distance < 1.5) ensures quality responses

### Phase 2: STT (`src/stt/base_stt.py`)
- Implemented using OpenAI Whisper (local `base` model)
- Audio written to temp file, transcribed, temp file cleaned up
- Fallback to SpeechRecognition (Google free API) if Whisper not available
- Configurable model size via `STT_MODEL` env variable

### Phase 3: TTS (`src/tts/base_tts.py`)
- Implemented using Edge TTS (free Microsoft neural voices)
- Default voice: `en-US-AriaNeural` (natural, friendly)
- Async streaming: collects audio chunks from Edge TTS stream
- Fallback to gTTS if edge-tts not installed

### Phase 4: Pipeline (`src/pipeline.py`)
- Full `STT → LLM → TTS` orchestration in `process_audio()`
- Text-only mode via `process_text()` (bypasses STT)
- Health monitoring via `health_check()`
- Proper cleanup of all resources on shutdown

### Phase 5: Server (`src/api/server.py`)
- All endpoints connected to real pipeline
- Auto-loads `.env` via `python-dotenv`
- Startup initializes all components automatically
- Graceful error handling and logging

## Testing

### Test Knowledge Base
```bash
python src/utils/kb_test.py
```

### Test API Endpoints
```bash
# Health check
curl http://localhost:8000/health

# Text chat
curl -X POST http://localhost:8000/chat/text -H "Content-Type: application/json" -d "{\"text\": \"What is your return policy?\"}"

# TTS test
curl "http://localhost:8000/chat/audio/Hello%20world" --output test_output.mp3

# STT test
curl -X POST http://localhost:8000/debug/stt -F "audio=@test_audio.wav"

# Full pipeline
curl -X POST http://localhost:8000/chat/audio -F "audio=@question.wav" --output response.mp3
```

### Run Unit Tests
```bash
pytest tests/ -v
```

## Project Structure

```
audio_support_agent/
├── src/
│   ├── stt/
│   │   ├── __init__.py
│   │   └── base_stt.py          # Whisper STT implementation
│   ├── llm/
│   │   ├── __init__.py
│   │   └── agent.py             # LLM agent with RAG (ChromaDB)
│   ├── tts/
│   │   ├── __init__.py
│   │   └── base_tts.py          # Edge TTS implementation
│   ├── api/
│   │   ├── __init__.py
│   │   └── server.py            # FastAPI server
│   ├── utils/
│   │   ├── __init__.py
│   │   └── kb_test.py           # Knowledge base testing utility
│   ├── __init__.py
│   └── pipeline.py              # Main STT→LLM→TTS orchestrator
├── docs/
│   └── RAG_IMPLEMENTATION_GUIDE.md
├── tests/
│   └── test_stt.py              # Unit tests
├── data/                        # ChromaDB storage (auto-created)
├── requirements.txt
├── .env.example                 # Environment template
├── .env                         # Your environment config
├── streamlit_app.py             # Testing UI
└── README.md                    # This file
```

## Troubleshooting

| Issue | Solution |
|-------|---------|
| Server won't start | Check if port 8000 is in use: `netstat -ano \| findstr 8000` |
| STT empty result | Ensure audio is WAV format, 16kHz recommended |
| LLM not responding | Verify `GROQ_API_KEY` is set in `.env` |
| TTS silent output | Check Edge TTS is installed: `pip install edge-tts` |
| Import errors | Run full install command from Setup section |
| Health shows unhealthy | Check server logs for specific component errors |