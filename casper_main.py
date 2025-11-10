# =============================================================================
# Casper Voice AI Assistant with AutoGen Integration
# =============================================================================
# This script creates a LiveKit voice agent that uses AutoGen for LLM processing
# while maintaining LiveKit's STT, TTS, and VAD capabilities with speaker diarization.

from dotenv import load_dotenv
import os
from typing import AsyncIterable
import logging

# LiveKit core components for voice agent functionality
from livekit import agents
from livekit.agents import Agent, AgentSession, RoomInputOptions, llm, ModelSettings
# Plugins for speech processing and noise cancellation
from livekit.plugins import silero, speechmatics, noise_cancellation
# OpenAI plugins for TTS and LLM (LLM used as fallback)
from livekit.plugins.openai import TTS, LLM
from livekit.plugins import deepgram

# Import our AutoGen bridge module
from autogen_bridge import get_autogen_manager
from team_handoff import get_background_processor

# Load environment variables (.env file)
load_dotenv()

# Configure detailed logging for debugging agent behavior
logging.basicConfig(level=logging.INFO)  # Changed from DEBUG to INFO
logger = logging.getLogger(__name__)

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
        logger.debug("=== llm_node called ===")
        logger.debug(f"Chat context has {len(chat_ctx.items)} items")
        
        # =================================================================
        # Step 1: Extract the user's latest message from chat context
        # =================================================================
        # LiveKit maintains a chat context with all conversation history.
        # We need to find the most recent user message (from STT) to respond to.
        user_text = None
        for item in reversed(chat_ctx.items):  # Search backwards for latest message
            logger.debug(f"Chat item: type={item.type}, role={getattr(item, 'role', None)}")
            if item.type == "message" and item.role == "user":
                user_text = item.text_content
                logger.debug(f"Found user text: '{user_text}'")
                break

        # If no user message found, return empty generator (no response needed)
        if not user_text:
            logger.warning("No user text found in chat context!")
            async def _empty():
                if False:  # This ensures the generator is empty
                    yield ""  # pragma: no cover
            return _empty()

        logger.info(f"Processing user input: '{user_text}'")

        # =================================================================
        # Step 1.5: Check if this is a response to a pending question
        # =================================================================
        # If there are pending questions from the planner team, treat this as a response
        # Also check if this looks like a chess-related response (rating, tactics, etc.)
        chess_keywords = ['rating', 'tactics', 'opening', 'endgame', 'beginner', 'intermediate', 'advanced', 'hundred', 'elo']
        is_chess_response = any(keyword in user_text.lower() for keyword in chess_keywords)
        
        if (self.autogen_manager.agent_router.pending_user_questions or 
            (hasattr(self.autogen_manager.agent_router, '_last_context') and 
             self.autogen_manager.agent_router._last_context == 'chess' and is_chess_response)):
            logger.info(f"🗣️ User response to pending question: '{user_text}'")
            await self.autogen_manager.agent_router.submit_user_response(user_text)
            
            # Return acknowledgment
            async def _ack():
                yield "Got it, thanks for the clarification!"
            return _ack()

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
    
    # Start background processing
    await agent_instance.autogen_manager.agent_router.start_background_processing()
    
    # Configure session with more responsive VAD settings
    logger.info("Configuring session...")
    
    # Configure VAD to be more patient for complete sentences
    vad = silero.VAD.load(
        min_speech_duration=0.2,      # Longer speech required to start
        min_silence_duration=1.5,     # Wait longer after speech ends  
        prefix_padding_duration=0.3,  # Padding duration
        activation_threshold=0.7,     # Higher threshold for clear speech
        max_buffered_speech=60.0,     # Max speech buffer
        sample_rate=16000,            # 16KHz sample rate
        force_cpu=True,               # Force CPU (better for Pi)
    )
    
    # Speech-to-Text: Deepgram STT with speaker diarization
    stt = deepgram.STT(
        enable_diarization=True,  # Identify individual speakers
        # Format: [Speaker S1] Hello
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
            await session.say(f"I need some clarification: {question}")
            logger.info(f"🔊 CASPER TTS OUTPUT: 'I need some clarification: {question[:50]}...'")
        except Exception as e:
            logger.error(f"Error speaking question: {e}")
    
    agent_instance.autogen_manager.agent_router.set_user_input_callback(handle_user_question)
    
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
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
