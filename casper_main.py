# =============================================================================
# Casper Voice AI Assistant with AutoGen Integration
# =============================================================================
# This script creates a LiveKit voice agent that uses AutoGen for LLM processing
# while maintaining LiveKit's STT, TTS, and VAD capabilities with speaker diarization.

from dotenv import load_dotenv
import os
from typing import AsyncIterable
import logging
import signal
import sys
import asyncio
import time
import threading
import atexit
from pathlib import Path
from datetime import datetime
from pathlib import Path

# LiveKit core components for voice agent functionality
from livekit import agents
from livekit.agents import Agent, AgentSession, RoomInputOptions, llm, ModelSettings
# Plugins for speech processing and noise cancellation
from livekit.plugins import silero, speechmatics, deepgram, noise_cancellation
# OpenAI plugins for TTS and LLM (LLM used as fallback)
from livekit.plugins.openai import TTS, LLM

# Import our AutoGen bridge module
from autogen_bridge import get_autogen_manager
from team_handoff import get_background_processor

# Load environment variables (.env file)
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

# Configure logging with file handler
log_dir = Path(__file__).parent / 'logs'
log_dir.mkdir(exist_ok=True)
log_file = log_dir / f'casper_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

# Set up logging to both console and file
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s %(name)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)
logger.info(f"📝 Logging to: {log_file}")

# Reduce noise from external libraries
logging.getLogger("livekit.agents").setLevel(logging.ERROR)  # Only show errors
logging.getLogger("livekit.plugins").setLevel(logging.ERROR)
logging.getLogger("speechmatics").setLevel(logging.ERROR)
logging.getLogger("autogen_core").setLevel(logging.ERROR)
logging.getLogger("autogen_agentchat").setLevel(logging.ERROR)
logging.getLogger("autogen_ext").setLevel(logging.ERROR)

# =============================================================================
# Force Exit Timer on Shutdown
# =============================================================================
shutdown_timer = None
shutdown_started = False
first_interrupt_time = None

def force_exit_handler(signum, frame):
    """Handle Ctrl+C with immediate force exit option."""
    global first_interrupt_time
    
    if first_interrupt_time is None:
        # First Ctrl+C - start graceful shutdown
        first_interrupt_time = time.time()
        print("\n🛑 Shutting down gracefully...")
        print("💡 Press Ctrl+C again within 5 seconds to force immediate exit")
        
        # Start a timer to auto-force-exit after 15 seconds
        def auto_force_exit():
            time.sleep(15)
            print("\n⏱️ Shutdown timeout (15s) - forcing exit...")
            os._exit(0)
        
        timer = threading.Thread(target=auto_force_exit, daemon=True)
        timer.start()
        
        # Let Python continue with normal shutdown
        return
    else:
        # Second Ctrl+C - force exit immediately
        elapsed = time.time() - first_interrupt_time
        print(f"\n⚡ Force exit after {elapsed:.1f}s")
        os._exit(0)

# Install signal handler BEFORE any other imports that might override it
signal.signal(signal.SIGINT, force_exit_handler)
signal.signal(signal.SIGTERM, force_exit_handler)

# Old atexit approach (keeping as backup)
def start_shutdown_timer():
    """Backup timer started by atexit."""
    global shutdown_timer, shutdown_started
    
    if shutdown_started:
        return
    
    shutdown_started = True
    
    def force_exit_after_timeout():
        time.sleep(20)  # Longer timeout as backup
        logger.warning("⚠️ Atexit timeout (20s) - forcing exit...")
        os._exit(0)
    
    shutdown_timer = threading.Thread(target=force_exit_after_timeout, daemon=True)
    shutdown_timer.start()

# Register atexit to start timer when shutdown begins
atexit.register(start_shutdown_timer)

# Reduce verbosity of specific loggers
logging.getLogger("autogen_core.events").setLevel(logging.WARNING)
logging.getLogger("autogen_agentchat").setLevel(logging.WARNING)
logging.getLogger("autogen_ext").setLevel(logging.WARNING)

# =============================================================================
# Custom AutoGen Bridge Agent Class
# =============================================================================
class AutoGenBridgeAgent(Agent):
    """
    Custom LiveKit Agent that bridges to AutoGen for LLM processing.
    
    This class inherits from LiveKit's Agent base class but overrides the
    llm_node method to use AutoGen instead of LiveKit's built-in LLM.
    This allows us to leverage AutoGen's advanced conversational capabilities
    while keeping LiveKit's excellent STT, TTS, and VAD components.
    """
    
    def __init__(self):
        """
        Initialize the AutoGen bridge agent.
        """
        logger.info("Initializing AutoGenBridgeAgent")
        # Pass minimal instructions since AutoGen handles the actual behavior
        super().__init__(instructions="")
        
        # Get the AutoGen manager instance
        self.autogen_manager = get_autogen_manager()
        
        # ✨ Multi-user tracking
        self.current_speaker = None
        self.speaker_metadata = {}  # Track speaker info from STT

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tool_ctx: list[llm.FunctionTool],
        model_settings: ModelSettings,
    ) -> AsyncIterable[str]:
        """
        Override LiveKit's default LLM processing with AutoGen.
        
        This method is called by LiveKit whenever it needs to generate a response
        to user input. Instead of using LiveKit's LLM, we:
        1. Extract the user's message from the chat context
        2. Send it to our AutoGen assistant
        3. Stream the response back token by token for immediate TTS processing
        
        Args:
            chat_ctx: LiveKit's chat context containing conversation history
            tool_ctx: Available function tools (not used in this implementation)
            model_settings: LLM model settings (not used since we use AutoGen)
            
        Returns:
            AsyncIterable[str]: Stream of response tokens from AutoGen
        """
        # Extract the user's latest message from chat context
        user_text = None
        speaker_id = None
        
        for item in reversed(chat_ctx.items):  # Search backwards for latest message
            if item.type == "message" and item.role == "user":
                raw_text = item.text_content
                
                # ✨ PARSE SPEAKER ID FROM FORMATTED TEXT
                # Format: "[Speaker S1] message" or "[Speaker S2] message"
                import re
                speaker_match = re.match(r'\[Speaker (S\d+)\]\s*(.*)', raw_text)
                
                if speaker_match:
                    speaker_id = speaker_match.group(1)  # e.g., "S1", "S2"
                    user_text = speaker_match.group(2)   # The actual message
                    
                    # Update current speaker
                    if speaker_id != self.current_speaker:
                        self.current_speaker = speaker_id
                else:
                    # No speaker tag, use raw text
                    user_text = raw_text
                    speaker_id = None
                
                break

        # If no user message found, return empty generator
        if not user_text:
            async def _empty():
                if False:
                    yield ""
            return _empty()

        # Build speaker context for logging
        speaker_name = f"Speaker {speaker_id}" if speaker_id else "unknown"
        logger.info(f"💬 {speaker_name}: {user_text[:50]}..." if len(user_text) > 50 else f"💬 {speaker_name}: {user_text}")

        # ✨ Notify autogen_manager about current speaker
        if speaker_id is not None:
            self.autogen_manager.set_current_speaker(speaker_id)

        # Check for name identification pattern - ALWAYS check these first, regardless of pending intro
        name_patterns = [
            r"\bmy name is (\w+)\b",
            r"\bmy name'?s (\w+)\b",
            r"\bi'?m (\w+)\b",
            r"\bcall me (\w+)\b",
            r"\bthis is (\w+)(?: speaking)?\b",
        ]
        
        # Check for name patterns in ANY message from unknown speaker
        if speaker_id is not None:
            for pattern in name_patterns:
                match = re.search(pattern, user_text.lower())
                if match:
                    identified_name = match.group(1).capitalize()
                    # Check if this speaker is unknown (not yet identified)
                    current_name = self.autogen_manager.speaker_map.get(speaker_id, f"Speaker_{speaker_id}")
                    logger.info(f"🔍 Pattern matched! Name: {identified_name}, Current name: {current_name}")
                    if current_name.startswith("Speaker_"):
                        logger.info(f"👤 Name identified from pattern: {identified_name}")
                        self.autogen_manager.identify_speaker(speaker_id, identified_name)
                        
                        async def _ack():
                            yield f"Nice to meet you, {identified_name}! I'll remember that."
                        return _ack()
                    else:
                        logger.info(f"⏭️ Speaker already identified as {current_name}, skipping")
                    break  # Name already identified, skip
        
        # ✨ PRIORITY 1: Check for pending questions FIRST (more important than speaker intro)
        chess_keywords = ['rating', 'tactics', 'opening', 'endgame', 'beginner', 'intermediate', 'advanced', 'hundred', 'elo']
        is_chess_response = any(keyword in user_text.lower() for keyword in chess_keywords)
        
        if (self.autogen_manager.agent_router.pending_user_questions or 
            (hasattr(self.autogen_manager.agent_router, '_last_context') and 
             self.autogen_manager.agent_router._last_context == 'chess' and is_chess_response)):
            logger.info(f"🗣️ User response to pending question: '{user_text}'")
            await self.autogen_manager.agent_router.provide_user_response(user_text)
            
            # Return acknowledgment
            async def _ack():
                yield "Got it, continuing with your request..."
            return _ack()
        
        # PRIORITY 2: If we're waiting for a name intro and didn't find a pattern match, check for simple responses
        if (speaker_id is not None and
            self.autogen_manager.has_pending_intro() and 
            self.autogen_manager.get_pending_speaker() == speaker_id):
            
            # Check if it's a simple one-word response (likely a name)
            words = user_text.strip().split()
            if len(words) == 1 and words[0].isalpha():
                identified_name = words[0].capitalize()
                logger.info(f"👤 Name identified (simple response): {identified_name}")
                self.autogen_manager.identify_speaker(speaker_id, identified_name)
                
                async def _ack():
                    yield f"Nice to meet you, {identified_name}! I'll remember that."
                return _ack()
            
            # If no name detected, ask for it
            logger.info(f"🆕 Asking speaker {speaker_id} for their name")
            
            async def _ask_name():
                yield "Hello! I noticed you're a new voice. What's your name?"
            
            return _ask_name()

        # =================================================================
        # Step 2: Stream response from AutoGen with TTS logging
        # =================================================================
        # Delegate to the AutoGen manager for processing and log TTS output
        async def _tts_logged_stream():
            full_response = ""
            async for token in self.autogen_manager.process_user_input(user_text):
                full_response += token
                yield token
            
            # Log the complete response that will be spoken by TTS
            if full_response.strip():
                logger.info(f"🔊 CASPER TTS OUTPUT: '{full_response.strip()}'")
        
        return _tts_logged_stream()

# =============================================================================
# Main Application Entry Point
# =============================================================================
async def entrypoint(ctx: agents.JobContext):
    """
    Voice agent entry point with background processing support
    """
    
    logger.info("=== Starting Casper AutoGen Agent ===")
    
    # Create agent instance
    logger.info("Initializing AutoGenBridgeAgent")
    agent_instance = AutoGenBridgeAgent()
    
    # Initialize async components (web_searcher, MCP tools, etc.)
    logger.info("Initializing async components...")
    await agent_instance.autogen_manager.initialize()
    
    # Start background processing
    await agent_instance.autogen_manager.agent_router.start_background_processing()
    
    # Configure session with more responsive VAD settings
    logger.info("Configuring session...")
    
    # Configure VAD to capture speech earlier and be more sensitive to quieter voices
    vad = silero.VAD.load(
        min_speech_duration=0.05,     # Very quick - start detecting speech immediately
        min_silence_duration=0.6,     # Shorter wait for silence before finalizing  
        prefix_padding_duration=0.6,  # More padding to capture start of speech
        activation_threshold=0.3,     # Much lower = more sensitive to quiet speech
        max_buffered_speech=60.0,     # Max speech buffer
        sample_rate=16000,            # 16KHz sample rate
        force_cpu=True,               # Force CPU (better for Pi)
    )
    
    # Speech-to-Text: Choose provider via STT_PROVIDER env var (speechmatics or deepgram)
    stt_provider = os.getenv("STT_PROVIDER", "deepgram").lower()
    
    if stt_provider == "deepgram":
        # Deepgram STT - FREE tier: 45,000 minutes/month
        logger.info("🎤 Using Deepgram STT (free tier)")
        stt = deepgram.STT(
            model="nova-2",  # Latest model with best accuracy
            language="en-US",
            interim_results=True,  # Enable partial transcripts
            smart_format=True,  # Auto-format punctuation, capitalization
            punctuate=True,
            # Note: Deepgram diarization requires different API setup in LiveKit plugin
        )
    else:
        # Speechmatics STT with speaker diarization (requires paid plan)
        logger.info("🎤 Using Speechmatics STT")
        stt = speechmatics.STT(
            operating_point="enhanced",  # Best accuracy (vs standard/turbo)
            language="en",  # Primary language
            enable_partials=True,  # Enable partial transcripts for faster response
            enable_diarization=True,  # Enable speaker diarization
            max_delay=2.5,  # Give more time to capture complete words
            end_of_utterance_silence_trigger=0.8,  # Reduced - finalize quicker after speech ends
            speaker_active_format="[Speaker {speaker_id}] {text}",  # Format for speaker ID in output
            diarization_sensitivity=0.3,  # Lower = less aggressive speaker switching (reduce false speakers)
            prefer_current_speaker=True,  # Prefer keeping same speaker to reduce false switches
        )
    
    # Language Model: OpenAI LLM (used as fallback, overridden by our AutoGen bridge)
    llm_instance = LLM()  # Dummy LLM to ensure LiveKit calls our llm_node method
    
    # Text-to-Speech: OpenAI TTS with configurable model and voice
    tts = TTS(
        model=os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts"),  # TTS model
        voice=os.getenv("OPENAI_TTS_VOICE", "ballad"),           # Voice style
    )
    
    # Start the session
    logger.info("Session configured, starting...")
    session = AgentSession(
        stt=stt,
        tts=tts, 
        llm=llm_instance,
        vad=vad,
    )
    
    await session.start(
        room=ctx.room,
        agent=agent_instance,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )
    
    logger.info("Session started successfully")
    
    # Set up background result callback now that session is available
    async def speak_background_result(result: str):
        """Callback to speak background processing results"""
        logger.info(f"🔊 BACKGROUND RESULT READY: '{result[:100]}...'")
        try:
            await session.say(result)
            logger.info(f"🔊 CASPER TTS OUTPUT: '{result[:100]}...'")
        except Exception as e:
            logger.error(f"Error speaking background result: {e}")
    
    agent_instance.autogen_manager.agent_router.background_processor.set_result_callback(speak_background_result)
    
    # Set up user input callback for planner team questions
    async def handle_user_question(question: str, question_id: int):
        """Callback when planner team needs user input"""
        logger.info(f"🤔 PLANNER TEAM QUESTION: {question}")
        try:
            # Speak the question directly (planner already formatted it properly)
            await session.say(question)
            logger.info(f"🔊 CASPER TTS OUTPUT: '{question}'")
        except Exception as e:
            logger.error(f"Error speaking question: {e}")
    
    agent_instance.autogen_manager.agent_router.set_user_input_callback(handle_user_question)
    
    # Set up planner result callback for background planner completion
    async def handle_planner_result(result: str):
        """Callback when background planner team completes"""
        logger.info(f"✅ PLANNER TEAM COMPLETED: {result[:100]}...")
        try:
            await session.say(result)
            logger.info(f"🔊 CASPER TTS OUTPUT: '{result[:100]}...'")
        except Exception as e:
            logger.error(f"Error speaking planner result: {e}")
    
    agent_instance.autogen_manager.agent_router.set_planner_result_callback(handle_planner_result)
    
    # Send initial greeting
    greeting_message = "Hi! I'm Casper. How can I help?"
    logger.info(f"🔊 CASPER TTS OUTPUT: '{greeting_message}'")
    await session.say(greeting_message)
    logger.info("Initial greeting sent")
    
    # The session will now handle incoming audio and process it through our agent
    # Background processing will continue in parallel


# =============================================================================
# Application Startup
# =============================================================================
if __name__ == "__main__":
    """
    Start the LiveKit agent application.
    
    This uses LiveKit's CLI to handle:
    - Command-line argument parsing (console, dev, connect modes)
    - Worker process management
    - Room connection and management
    - Graceful shutdown handling
    
    Available commands:
    - console: Run in console mode for text-based testing
    - dev: Run in development mode with hot reload
    - connect --room <name>: Connect to a specific LiveKit room
    """
    
    # Print helpful startup message
    print("=" * 70)
    print("🚀 Starting Casper Voice Agent...")
    print("=" * 70)
    print("ℹ️  SHUTDOWN INSTRUCTIONS:")
    print("   • Press Ctrl+C → Starts graceful shutdown (15s timeout)")
    print("   • Press Ctrl+C again → Force immediate exit")
    print("=" * 70)
    print()
    
    try:
        agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
    except KeyboardInterrupt:
        logger.info("\n🛑 Shutting down gracefully...")
        # The signal handler will take care of the rest
    except Exception as e:
        logger.exception(f"❌ Unexpected error: {e}")
        sys.exit(1)

