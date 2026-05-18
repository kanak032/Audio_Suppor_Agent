"""
FastAPI Server for Audio Customer Support Agent

REST API endpoints for testing the audio support pipeline.
"""

from dotenv import load_dotenv
load_dotenv()  # Load .env file before any os.getenv() calls

import base64
import logging
import os
from contextlib import asynccontextmanager
from typing import Dict, Any, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.pipeline import AudioSupportPipeline, create_pipeline

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global pipeline instance
# ---------------------------------------------------------------------------
pipeline: Optional[AudioSupportPipeline] = None

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class TextRequest(BaseModel):
    """Request model for text-based queries."""
    text: str
    parameters: Optional[Dict[str, Any]] = {}


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    components: Dict[str, bool]
    message: str


class TranscriptData(BaseModel):
    user_input: Optional[str] = None
    agent_response: Optional[str] = None
    stt_time_ms: int = 0
    llm_time_ms: int = 0
    tts_time_ms: int = 0


class EnhancedAudioResponse(BaseModel):
    success: bool
    audio_response: Optional[str] = None   # base64-encoded MP3
    transcript: TranscriptData
    processing_time_ms: int


class EnhancedTextResponse(BaseModel):
    success: bool
    response_text: str
    processing_time_ms: int


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the pipeline on server startup and clean up on shutdown."""
    global pipeline

    try:
        logger.info("Starting Audio Support Agent API server...")

        stt_config = {
            "model": os.getenv("STT_MODEL", "base"),
        }

        llm_config = {
            "api_key": os.getenv("LLM_API_KEY", ""),
            "model": os.getenv("LLM_MODEL", ""),
            "temperature": 0.7,
        }

        tts_config = {
            "voice": os.getenv("TTS_VOICE", "en-US-AriaNeural"),
        }

        pipeline = await create_pipeline(stt_config, llm_config, tts_config)
        logger.info("Pipeline initialized successfully.")

    except Exception as e:
        logger.error(f"Failed to initialize pipeline: {str(e)}")
        # Allow server to start so /health can report the failure

    yield  # ── server is running ──

    logger.info("Shutting down Audio Support Agent API server...")
    if pipeline:
        try:
            await pipeline.cleanup()
            logger.info("Pipeline cleaned up successfully.")
        except Exception as e:
            logger.error(f"Error during cleanup: {str(e)}")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Audio Customer Support Agent API",
    description="REST API for testing the STT -> LLM -> TTS pipeline",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Audio Customer Support Agent API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check — shows status of all pipeline components."""
    global pipeline

    if not pipeline:
        return HealthResponse(
            status="unhealthy",
            components={
                "pipeline_initialized": False,
                "stt_ready": False,
                "llm_ready": False,
                "tts_ready": False,
            },
            message="Pipeline not initialized",
        )

    try:
        components = await pipeline.health_check()
        all_healthy = all(components.values())
        return HealthResponse(
            status="healthy" if all_healthy else "unhealthy",
            components=components,
            message="All components ready" if all_healthy else "Some components not ready",
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="error",
            components={},
            message=f"Health check failed: {str(e)}",
        )


@app.post("/chat/audio", response_model=EnhancedAudioResponse)
async def chat_audio(audio: UploadFile = File(...)):
    """
    Full pipeline: audio → STT → LLM → TTS.
    Returns JSON with base64-encoded audio, transcript, and timing.
    """
    global pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        audio_bytes = await audio.read()
        response_audio, transcript_data, total_time = await pipeline.process_audio_with_transcript(audio_bytes)

        audio_b64 = base64.b64encode(response_audio).decode("utf-8")

        return EnhancedAudioResponse(
            success=True,
            audio_response=audio_b64,
            transcript=TranscriptData(
                user_input=transcript_data.user_input,
                agent_response=transcript_data.agent_response,
                stt_time_ms=transcript_data.stt_time_ms,
                llm_time_ms=transcript_data.llm_time_ms,
                tts_time_ms=transcript_data.tts_time_ms,
            ),
            processing_time_ms=total_time,
        )
    except Exception as e:
        logger.error(f"Audio processing failed: {str(e)}")
        return EnhancedAudioResponse(
            success=False,
            audio_response=None,
            transcript=TranscriptData(user_input=None, agent_response=None),
            processing_time_ms=0,
        )


@app.post("/chat/text", response_model=EnhancedTextResponse)
async def chat_text(request: TextRequest):
    """Process a text query through the LLM + RAG pipeline."""
    global pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        agent_response, total_time = await pipeline.process_text_with_timing(request.text)
        return EnhancedTextResponse(
            success=True,
            response_text=agent_response,
            processing_time_ms=total_time,
        )
    except Exception as e:
        logger.error(f"Text processing failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Debug endpoints (required by assignment for individual component testing)
# ---------------------------------------------------------------------------

@app.post("/debug/stt")
async def debug_stt(audio: UploadFile = File(...)):
    """
    Test STT independently.
    Returns the raw transcription of the uploaded audio file.

    Usage:
        curl -X POST http://localhost:8000/debug/stt -F "audio=@test_audio.wav"
    """
    global pipeline
    if not pipeline or not pipeline.stt:
        raise HTTPException(status_code=503, detail="STT service not initialized")

    try:
        audio_bytes = await audio.read()
        transcription = await pipeline.stt.transcribe(audio_bytes)
        return {"transcription": transcription, "success": True}
    except Exception as e:
        logger.error(f"STT debug failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat/audio/{text}")
async def debug_tts(text: str):
    """
    Test TTS independently — converts the path parameter text to speech.
    Returns raw MP3 audio bytes.

    Usage:
        curl "http://localhost:8000/chat/audio/Hello%20world" --output test_output.mp3
    """
    global pipeline
    if not pipeline or not pipeline.tts:
        raise HTTPException(status_code=503, detail="TTS service not initialized")

    try:
        audio_bytes = await pipeline.tts.synthesize(text)
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"Content-Disposition": f'attachment; filename="response.mp3"'},
        )
    except Exception as e:
        logger.error(f"TTS debug failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
