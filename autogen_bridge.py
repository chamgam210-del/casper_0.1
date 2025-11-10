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
    """
    
    def __init__(self):
        """Initialize the AutoGen management system"""
        logger.info("Initializing AutoGen management system")
        
        # Initialize agent router
        self.agent_router = get_agent_router()
        
    async def process_user_input(self, user_input: str) -> AsyncIterable[str]:
        """
        Process user input through the agent router with background processing support
        """
        logger.info(f"Processing user input through agent router: '{user_input}'")
        
        try:
            async for token in self.agent_router.process_user_input(user_input):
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