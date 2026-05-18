"""
Audio Customer Support Agent Pipeline

Orchestrates the complete STT -> LLM -> TTS pipeline.
"""

import asyncio
import logging
import time
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass

@dataclass
class TranscriptData:
    """Data structure for transcript information including per-stage timing."""
    user_input: str
    agent_response: str
    stt_time_ms: int = 0
    llm_time_ms: int = 0
    tts_time_ms: int = 0

from src.stt.base_stt import BaseSTT, STTService
from src.llm.agent import BaseAgent, CustomerSupportAgent
from src.tts.base_tts import BaseTTS, TTSService


@dataclass
class PipelineConfig:
    """Configuration for the audio support pipeline."""
    stt_config: Dict[str, Any]
    llm_config: Dict[str, Any]
    tts_config: Dict[str, Any]
    enable_logging: bool = True


class AudioSupportPipeline:
    """
    Main pipeline class that orchestrates STT -> LLM -> TTS flow.
    """
    
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.stt: Optional[BaseSTT] = None
        self.llm_agent: Optional[BaseAgent] = None
        self.tts: Optional[BaseTTS] = None
        self.is_initialized = False
        
        if config.enable_logging:
            logging.basicConfig(level=logging.INFO)
            self.logger = logging.getLogger(__name__)
        else:
            self.logger = logging.getLogger(__name__)
            self.logger.setLevel(logging.CRITICAL)
    
    async def initialize(self) -> None:
        """Initialize all pipeline components (STT, LLM, TTS)."""
        try:
            self.logger.info("Initializing Audio Support Pipeline...")
            
            # Initialize STT service
            self.logger.info("Initializing STT service...")
            self.stt = STTService(self.config.stt_config)
            await self.stt.initialize()
            self.logger.info("STT service initialized successfully")
            
            # Initialize LLM Agent
            self.logger.info("Initializing LLM agent...")
            self.llm_agent = CustomerSupportAgent(self.config.llm_config)
            await self.llm_agent.initialize()
            self.logger.info("LLM agent initialized successfully")
            
            # Initialize TTS service
            self.logger.info("Initializing TTS service...")
            self.tts = TTSService(self.config.tts_config)
            await self.tts.initialize()
            self.logger.info("TTS service initialized successfully")
            
            # Verify all components
            if not all([self.stt.is_ready(), self.llm_agent.is_initialized, self.tts.is_ready()]):
                raise RuntimeError("Some pipeline components failed to initialize")
            
            self.is_initialized = True
            self.logger.info("Pipeline initialized successfully!")
            
        except Exception as e:
            self.logger.error(f"Pipeline initialization failed: {str(e)}")
            await self.cleanup()
            raise
    
    async def process_audio(self, audio_bytes: bytes, **kwargs) -> bytes:
        """Process audio through STT -> LLM -> TTS pipeline."""
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        try:
            # Step 1: Speech to Text
            self.logger.info("Converting speech to text...")
            text_input = await self.stt.transcribe(audio_bytes, **kwargs)
            self.logger.info(f"Transcribed text: {text_input}")
            
            # Step 2: Process with LLM Agent
            self.logger.info("Processing query with LLM agent...")
            agent_response = await self.llm_agent.process_query(text_input, **kwargs)
            self.logger.info(f"Agent response: {agent_response}")
            
            # Step 3: Text to Speech
            self.logger.info("Converting response to speech...")
            response_audio = await self.tts.synthesize(agent_response, **kwargs)
            self.logger.info("Audio response generated successfully")
            
            return response_audio
            
        except Exception as e:
            self.logger.error(f"Pipeline processing failed: {str(e)}")
            raise
    
    async def process_text(self, text_input: str, **kwargs) -> Tuple[str, bytes]:
        """Process text input (bypasses STT, useful for testing)."""
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        try:
            # Process with LLM Agent
            self.logger.info(f"Processing text query: {text_input}")
            agent_response = await self.llm_agent.process_query(text_input, **kwargs)
            
            # Convert to speech
            response_audio = await self.tts.synthesize(agent_response, **kwargs)
            
            return agent_response, response_audio
            
        except Exception as e:
            self.logger.error(f"Text processing failed: {str(e)}")
            raise
    
    async def process_audio_with_transcript(self, audio_bytes: bytes, **kwargs) -> Tuple[bytes, TranscriptData, int]:
        """
        Process audio and capture transcript data + timing.
        Returns: (response_audio, transcript_data, processing_time_ms)
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized")
        
        start_time = time.time()
        
        # 1. STT
        stt_start = time.time()
        user_input = await self.stt.transcribe(audio_bytes)
        stt_time = int((time.time() - stt_start) * 1000)
        
        # 2. LLM
        llm_start = time.time()
        agent_response = await self.llm_agent.process_query(user_input)
        llm_time = int((time.time() - llm_start) * 1000)
        
        # 3. TTS
        tts_start = time.time()
        response_audio = await self.tts.synthesize(agent_response)
        tts_time = int((time.time() - tts_start) * 1000)
        
        total_time = int((time.time() - start_time) * 1000)
        
        transcript_data = TranscriptData(
            user_input=user_input,
            agent_response=agent_response,
            stt_time_ms=stt_time,
            llm_time_ms=llm_time,
            tts_time_ms=tts_time,
        )

        return response_audio, transcript_data, total_time

    async def process_text_with_timing(self, text: str, **kwargs) -> Tuple[str, int]:
        """Process text and capture processing time"""
        start_time = time.time()
        
        agent_response = await self.llm_agent.process_query(text)
        
        total_time = int((time.time() - start_time) * 1000)
        
        return agent_response, total_time

    def _create_transcript_data(self, user_input: str, agent_response: str) -> TranscriptData:
        """Create structured transcript data"""
        return TranscriptData(user_input=user_input, agent_response=agent_response)

    async def health_check(self) -> Dict[str, bool]:
        """Check health status of all pipeline components."""
        return {
            "pipeline_initialized": self.is_initialized,
            "stt_ready": self.stt.is_ready() if self.stt else False,
            "llm_ready": self.llm_agent.is_initialized if self.llm_agent else False,
            "tts_ready": self.tts.is_ready() if self.tts else False,
        }
    
    async def cleanup(self) -> None:
        """Cleanup all pipeline resources."""
        self.logger.info("Cleaning up pipeline resources...")
        try:
            if self.stt:
                await self.stt.cleanup()
            if self.llm_agent:
                await self.llm_agent.cleanup()
            if self.tts:
                await self.tts.cleanup()
                
            self.stt = None
            self.llm_agent = None
            self.tts = None
            self.is_initialized = False
            self.logger.info("Pipeline cleanup completed")
        except Exception as e:
            self.logger.error(f"Cleanup failed: {str(e)}")
            raise


async def create_pipeline(
    stt_config: Dict[str, Any],
    llm_config: Dict[str, Any],
    tts_config: Dict[str, Any],
    enable_logging: bool = True
) -> AudioSupportPipeline:
    """Factory function to create and initialize a pipeline."""
    config = PipelineConfig(
        stt_config=stt_config,
        llm_config=llm_config,
        tts_config=tts_config,
        enable_logging=enable_logging
    )
    pipeline = AudioSupportPipeline(config)
    await pipeline.initialize()
    return pipeline


if __name__ == "__main__":
    async def main():
        stt_config = {"model": "base"}
        llm_config = {"temperature": 0.7}
        tts_config = {"voice": "en-US-AriaNeural"}
        
        pipeline = await create_pipeline(stt_config, llm_config, tts_config)
        
        # Test with text input
        response_text, response_audio = await pipeline.process_text(
            "What is your return policy?"
        )
        print(f"Response: {response_text}")
        print(f"Audio size: {len(response_audio)} bytes")
        
        await pipeline.cleanup()
    
    asyncio.run(main())