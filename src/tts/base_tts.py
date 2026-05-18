"""
Base Text-to-Speech (TTS) Interface

Implementation: Edge TTS (free Microsoft voices, no API key needed)
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
import io


class BaseTTS(ABC):
    """Abstract base class for Text-to-Speech implementations."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_initialized = False
    
    @abstractmethod
    async def initialize(self) -> None:
        pass
    
    @abstractmethod
    async def synthesize(self, text: str, **kwargs) -> bytes:
        pass
    
    @abstractmethod
    async def synthesize_stream(self, text: str, **kwargs) -> io.BytesIO:
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        pass
    
    def is_ready(self) -> bool:
        return self.is_initialized


class TTSService(BaseTTS):
    """TTS implementation using Edge TTS (free Microsoft neural voices)."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.client = None
        self.voice_id = None
        self.model = None
        self.voice = self.config.get("voice", "en-US-AriaNeural")
    
    async def initialize(self) -> None:
        """Initialize Edge TTS - no API key required."""
        try:
            import edge_tts
            self.client = edge_tts
            self.voice = self.config.get("voice", "en-US-AriaNeural")
            self.is_initialized = True
            print(f"Edge TTS initialized with voice: {self.voice}")
        except ImportError:
            try:
                from gtts import gTTS
                self._use_gtts = True
                self.is_initialized = True
                print("gTTS fallback initialized")
            except ImportError:
                raise RuntimeError("Install edge-tts or gTTS: pip install edge-tts")
    
    async def synthesize(self, text: str, **kwargs) -> bytes:
        """Convert text to speech audio bytes (MP3)."""
        if not self.is_ready():
            raise RuntimeError("TTS service not initialized")
        if not text.strip():
            raise ValueError("Text cannot be empty")
        
        if getattr(self, '_use_gtts', False):
            from gtts import gTTS
            tts = gTTS(text=text, lang='en', slow=False)
            buf = io.BytesIO()
            tts.write_to_fp(buf)
            buf.seek(0)
            return buf.read()
        
        import edge_tts
        voice = kwargs.get("voice", self.voice)
        communicate = edge_tts.Communicate(text=text, voice=voice)
        audio_bytes = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes += chunk["data"]
        if not audio_bytes:
            raise RuntimeError("Edge TTS returned empty audio")
        return audio_bytes
    
    async def synthesize_stream(self, text: str, **kwargs) -> io.BytesIO:
        """Stream text-to-speech synthesis."""
        if not self.is_ready():
            raise RuntimeError("TTS service not initialized")
        audio_data = await self.synthesize(text, **kwargs)
        buf = io.BytesIO(audio_data)
        buf.seek(0)
        return buf
    
    async def cleanup(self) -> None:
        """Cleanup TTS resources."""
        self.client = None
        self.is_initialized = False
    
    async def get_available_voices(self) -> List[Dict[str, Any]]:
        """Get available Edge TTS voices."""
        if not self.is_ready():
            raise RuntimeError("TTS service not initialized")
        try:
            import edge_tts
            voices = await edge_tts.list_voices()
            return [{"voice_id": v["ShortName"], "name": v["FriendlyName"],
                     "language": v["Locale"], "gender": v["Gender"]} for v in voices]
        except Exception:
            return []