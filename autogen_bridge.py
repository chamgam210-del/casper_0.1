# =============================================================================
# AutoGen Bridge Module
# =============================================================================
# This module handles all AutoGen-related functionality and provides a clean
# interface for the LiveKit agent to use the sophisticated agent routing system.

import os
import logging
from typing import AsyncIterable

# Import our agent router
from agent_router import get_agent_router

# Configure logging
logger = logging.getLogger(__name__)

# Reduce AutoGen logging verbosity
logging.getLogger("autogen_core.events").setLevel(logging.WARNING)
logging.getLogger("autogen_agentchat").setLevel(logging.WARNING)
logging.getLogger("autogen_ext").setLevel(logging.WARNING)

# =============================================================================
# AutoGen Manager with Agent Router
# =============================================================================
class AutoGenManager:
    """
    Manages the AutoGen agent routing system and provides methods for processing user input.
    Now uses sophisticated routing between DirectAnswer and PlannerTeam agents.
    Supports multi-user tracking with speaker diarization.
    """
    
    def __init__(self):
        """Initialize the AutoGen management system"""
        logger.info("Initializing AutoGen management system with multi-user support")
        
        # Initialize agent router
        self.agent_router = get_agent_router()
        self._initialized = False
        
        # ✨ Multi-user tracking
        self.current_speaker_id = None
        self.speaker_map = {}  # speaker_id -> user_name
        self.conversation_participants = set()  # All speakers in this session
        self.pending_speaker_intro = None  # Speaker ID waiting for name introduction
        self.unknown_speaker_count = {}  # Track how many times unknown speaker has spoken
    
    async def initialize(self):
        """Complete async initialization of agent router."""
        if not self._initialized:
            logger.info("🔄 Completing async initialization of AutoGen manager...")
            await self.agent_router.initialize()
            self._initialized = True
            logger.info("✅ AutoGen manager fully initialized")
    
    def set_current_speaker(self, speaker_id: str):
        """Update current speaker and notify agent router."""
        # Check if this is a new unknown speaker (track BEFORE updating current speaker)
        if speaker_id not in self.speaker_map:
            # Track unknown speaker - increment count every time they speak
            self.unknown_speaker_count[speaker_id] = self.unknown_speaker_count.get(speaker_id, 0) + 1
            
            # DISABLED: Speaker introduction can block user responses to planner questions
            # After 2 utterances from unknown speaker, ask for their name
            # if self.unknown_speaker_count[speaker_id] >= 2 and self.pending_speaker_intro != speaker_id:
            #     self.pending_speaker_intro = speaker_id
            #     logger.info(f"⚠️ Unknown speaker {speaker_id} detected (count: {self.unknown_speaker_count[speaker_id]}) - requesting introduction")
            # else:
            logger.info(f"🆕 New speaker {speaker_id} detected (count: {self.unknown_speaker_count[speaker_id]})")
        
        if speaker_id != self.current_speaker_id:
            old_speaker = self.current_speaker_id
            self.current_speaker_id = speaker_id
            self.conversation_participants.add(speaker_id)
            
            user_name = self.speaker_map.get(speaker_id, f"Speaker_{speaker_id}")
            
            logger.info(f"🎤 Speaker changed: {old_speaker} → {speaker_id} ({user_name})")
            
            # Notify agent router
            self.agent_router.set_current_user(speaker_id, user_name)
    
    def has_pending_intro(self) -> bool:
        """Check if there's a speaker waiting for introduction."""
        return self.pending_speaker_intro is not None
    
    def get_pending_speaker(self) -> str:
        """Get the speaker ID waiting for introduction."""
        return self.pending_speaker_intro
    
    def identify_speaker(self, speaker_id: str, name: str):
        """Map a speaker ID to a known name."""
        if speaker_id:
            self.speaker_map[speaker_id] = name
            logger.info(f"👤 Speaker identified: {speaker_id} = {name}")
            
            # Clear pending intro for this speaker
            if self.pending_speaker_intro == speaker_id:
                self.pending_speaker_intro = None
                logger.info(f"✅ Cleared pending intro for {speaker_id}")
            
            # Update in agent router
            self.agent_router.set_current_user(speaker_id, name)
        else:
            logger.warning(f"Cannot identify speaker: speaker_id is None")
    
    def get_speaker_name(self, speaker_id: str = None) -> str:
        """Get the name for a speaker ID."""
        sid = speaker_id or self.current_speaker_id
        if sid is None:
            return "User"
        return self.speaker_map.get(sid, f"Speaker_{sid}")
        
    async def process_user_input(self, user_input: str) -> AsyncIterable[str]:
        """
        Process user input through the agent router with background processing support
        and multi-user awareness.
        
        Detects if user is responding to a pending question from user_proxy agent.
        """
        speaker_id = self.current_speaker_id
        speaker_name = self.get_speaker_name(speaker_id)
        
        # ✨ Check if user is responding to a pending question
        if self.agent_router.pending_user_questions:
            logger.info(f"💬 Answering pending question")
            # User is answering a question from user_proxy agent
            await self.agent_router.provide_user_response(user_input)
            # Don't yield anything - the planner team will continue and produce output
            return
        
        # ✨ Name identification is now handled in casper_main.py with proper gating
        # This ensures we only detect names when we're actually asking for them (after 2 utterances)
        
        try:
            # Process through agent router with speaker context
            async for token in self.agent_router.process_user_input(
                user_input,
                speaker_id=speaker_id,
                speaker_name=speaker_name
            ):
                yield token
                
        except Exception as e:
            logger.error(f"Error in AutoGen processing: {e}")
            yield f"I encountered an error: {str(e)}"


# =============================================================================
# Global AutoGen Manager Instance
# =============================================================================
# Create a single instance to be used by the LiveKit agent
_autogen_manager = None

def get_autogen_manager() -> AutoGenManager:
    """Get or create the global AutoGen manager instance."""
    global _autogen_manager
    if _autogen_manager is None:
        _autogen_manager = AutoGenManager()
    return _autogen_manager