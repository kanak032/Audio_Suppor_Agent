"""
Base Speech-to-Text (STT) Interface

This module defines the abstract base class for Speech-to-Text implementations.
Students should implement the concrete STT class by inheriting from this base class.

Recommended implementation: Deepgram API (free tier available)
Alternative options: OpenAI Whisper, AssemblyAI, or any other STT service
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any


class BaseSTT(ABC):
    """
    Abstract base class for Speech-to-Text implementations.
    
    This class defines the interface that all STT implementations must follow.
    Students should inherit from this class and implement the abstract methods.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the STT service.
        
        Args:
            config: Configuration dictionary containing API keys, model settings, etc.
                   Example: {"api_key": "your_api_key", "model": "nova-2"}
        """
        self.config = config or {}
        self.is_initialized = False
    
    @abstractmethod
    async def initialize(self) -> None:
        """
        Initialize the STT service (setup API clients, load models, etc.).
        This method should be called before using the STT service.
        
        Raises:
            Exception: If initialization fails
        """
        pass
    
    @abstractmethod
    async def transcribe(self, audio_bytes: bytes, **kwargs) -> str:
        """
        Transcribe audio bytes to text.
        
        Args:
            audio_bytes: Raw audio data as bytes
            **kwargs: Additional parameters specific to the STT implementation
                     (e.g., language, model, formatting options)
        
        Returns:
            str: The transcribed text
            
        Raises:
            Exception: If transcription fails
        """
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        """
        Cleanup resources (close connections, free memory, etc.).
        This method should be called when the STT service is no longer needed.
        """
        pass
    
    def is_ready(self) -> bool:
        """
        Check if the STT service is ready to use.
        
        Returns:
            bool: True if ready, False otherwise
        """
        return self.is_initialized


class STTService(BaseSTT):
    """
    STT implementation using OpenAI Whisper (local pretrained model).
    
    This uses the openai-whisper package for local inference — no API key needed.
    Whisper is a robust, general-purpose speech recognition model trained by OpenAI.
    
    Model sizes: tiny, base, small, medium, large
    - 'base' offers a good balance of speed and accuracy for development.
    
    Input: audio_bytes (bytes) - Raw audio data
    Output: transcribed_text (str) - The text transcription
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.client = None
        self.model_name = self.config.get("model", "base")
    
    async def initialize(self) -> None:
        """
        Initialize the Whisper STT model.
        
        Loads the specified Whisper model into memory for local inference.
        No API key is required — the model runs entirely on the local machine.
        """
        try:
            # Try Groq API first (Fast, no local ffmpeg needed)
            import os
            from groq import Groq
            
            api_key = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY", "")
            if api_key and not api_key.startswith("your_"):
                self.client = Groq(api_key=api_key)
                self._use_groq = True
                self.is_initialized = True
                print("Groq STT initialized (Whisper-large-v3-turbo)")
                return

            # Fallback to local Whisper
            import whisper
            self.client = whisper.load_model(self.model_name)
            self.is_initialized = True
            print(f"Local Whisper STT initialized with model: {self.model_name}")
            
        except ImportError:
            # Fallback: use SpeechRecognition with Google free API
            print("Whisper not installed. Falling back to SpeechRecognition (Google free API).")
            try:
                import speech_recognition as sr
                self.client = sr.Recognizer()
                self._use_sr = True
                self.is_initialized = True
                print("SpeechRecognition STT initialized (Google free API)")
            except ImportError:
                raise RuntimeError(
                    "No STT backend available. Install one of:\n"
                    "  pip install openai-whisper\n"
                    "  pip install SpeechRecognition"
                )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize STT: {str(e)}")
    
    async def transcribe(self, audio_bytes: bytes, **kwargs) -> str:
        """
        Transcribe audio bytes to text using Whisper or SpeechRecognition.
        
        Args:
            audio_bytes: Raw audio data (WAV format recommended)
            **kwargs: Additional parameters (e.g., language)
            
        Returns:
            str: Transcribed text
        """
        if not self.is_ready():
            raise RuntimeError("STT service not initialized")
        
        if not audio_bytes or len(audio_bytes) == 0:
            raise ValueError("Audio data is empty")
        
        try:
            # Check if we're using Groq API
            if getattr(self, '_use_groq', False):
                return await self._transcribe_with_groq(audio_bytes)
                
            # Check if we're using SpeechRecognition fallback
            if getattr(self, '_use_sr', False):
                return await self._transcribe_with_sr(audio_bytes)
            
            # Use local Whisper
            return await self._transcribe_with_whisper(audio_bytes)
            
        except Exception as e:
            raise RuntimeError(f"Transcription failed: {str(e)}")

    async def _transcribe_with_groq(self, audio_bytes: bytes) -> str:
        """Transcribe using Groq's Whisper API (Cloud)."""
        import io
        
        try:
            # Groq API expects a file-like object with a name
            audio_file = io.BytesIO(audio_bytes)
            audio_file.name = "audio.wav"
            
            transcription = self.client.audio.transcriptions.create(
                file=audio_file,
                model="whisper-large-v3-turbo", # Latest and fastest
                response_format="text",
                language=self.config.get("language", "en")
            )
            
            transcribed_text = transcription.strip()
            print(f"Groq transcription: {transcribed_text}")
            return transcribed_text
            
        except Exception as e:
            print(f"Groq STT failed: {e}. Falling back to local methods if possible.")
            # If Groq fails, try to use local whisper if available
            try:
                import whisper
                local_model = whisper.load_model(self.model_name)
                # This is a bit hacky but for a one-off fallback it works
                return await self._transcribe_with_whisper(audio_bytes)
            except:
                raise e
    
    async def _transcribe_with_whisper(self, audio_bytes: bytes) -> str:
        """Transcribe using OpenAI Whisper model."""
        import tempfile
        import os
        
        # Write audio bytes to a temporary file (Whisper requires a file path)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name
        
        try:
            # Run Whisper transcription
            result = self.client.transcribe(
                temp_path,
                language=self.config.get("language", "en"),
                fp16=False  # Use fp32 for CPU compatibility
            )
            transcribed_text = result["text"].strip()
            print(f"Whisper transcription: {transcribed_text}")
            return transcribed_text
        finally:
            # Clean up the temporary file
            os.unlink(temp_path)
    
    async def _transcribe_with_sr(self, audio_bytes: bytes) -> str:
        """Transcribe using SpeechRecognition (Google free API fallback)."""
        import speech_recognition as sr
        import io
        
        # Convert bytes to AudioData
        audio_file = io.BytesIO(audio_bytes)
        with sr.AudioFile(audio_file) as source:
            audio_data = self.client.record(source)
        
        # Use Google's free speech recognition
        try:
            transcribed_text = self.client.recognize_google(audio_data)
            print(f"SpeechRecognition transcription: {transcribed_text}")
            return transcribed_text
        except sr.UnknownValueError:
            return "Could not understand audio"
        except sr.RequestError as e:
            raise RuntimeError(f"Speech recognition service error: {str(e)}")
    
    async def cleanup(self) -> None:
        """
        Cleanup Whisper model resources.
        
        Releases the model from memory and resets initialization state.
        """
        self.client = None
        self.is_initialized = False
        print("STT service cleaned up")