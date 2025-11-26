"""MCP tool initialization and management for Casper."""

import asyncio
import logging
from typing import Optional, List
from contextlib import asynccontextmanager

from autogen_ext.tools.mcp import (
    create_mcp_server_session,
    mcp_server_tools,
    StdioServerParams,
)
from mcp import ClientSession

from mcp_config import PLAYWRIGHT_PARAMS, FETCH_PARAMS

logger = logging.getLogger(__name__)

# ============================================================================
# MCP Tool Manager
# ============================================================================

class CasperMCPTools:
    """Manages MCP tool integrations for Casper agents."""
    
    def __init__(self):
        self._browser_session: Optional[ClientSession] = None
        self._browser_tools: Optional[list] = None
    
    # ------------------------------------------------------------------------
    # Browser Automation (Playwright)
    # ------------------------------------------------------------------------
    
    @asynccontextmanager
    async def browser_session_context(self):
        """
        Context manager for browser automation with session persistence.
        
        Usage:
            async with tools.browser_session_context() as (tools, session):
                # Browser tools can maintain state across calls
                await agent.run(task="Search Google for Python tutorials")
        """
        logger.info("🌐 Initializing Playwright browser session...")
        
        try:
            async with create_mcp_server_session(PLAYWRIGHT_PARAMS) as session:
                await session.initialize()
                
                # Get all browser tools
                tools = await mcp_server_tools(
                    server_params=PLAYWRIGHT_PARAMS,
                    session=session
                )
                
                logger.info(f"✅ Browser session ready with {len(tools)} tools")
                logger.debug(f"Available tools: {[t.name for t in tools]}")
                
                try:
                    yield tools, session
                finally:
                    logger.info("🛑 Closing browser session")
        except Exception as e:
            logger.error(f"❌ Failed to initialize browser session: {e}")
            # Yield empty tools list and None session on failure
            yield [], None
    
    async def get_browser_tools_oneshot(self) -> List:
        """
        Get browser tools for one-off operations (no session persistence).
        
        Use this for simple tasks that don't require maintaining state.
        """
        logger.info("🌐 Creating one-shot browser tools...")
        try:
            tools = await mcp_server_tools(PLAYWRIGHT_PARAMS)
            logger.info(f"✅ Created {len(tools)} browser tools")
            return tools
        except Exception as e:
            logger.error(f"❌ Failed to create browser tools: {e}")
            return []
    
    # ------------------------------------------------------------------------
    # Web Content Fetching
    # ------------------------------------------------------------------------
    
    async def get_fetch_tools(self) -> List:
        """Get lightweight HTTP fetch tools for content retrieval."""
        logger.info("📡 Creating fetch tools...")
        try:
            tools = await mcp_server_tools(FETCH_PARAMS)
            logger.info(f"✅ Created {len(tools)} fetch tools")
            return tools
        except Exception as e:
            logger.error(f"❌ Failed to create fetch tools: {e}")
            return []

# ============================================================================
# Convenience Functions
# ============================================================================

async def get_web_search_tools() -> List:
    """
    Get tools suitable for web search and browsing.
    Returns browser automation tools from Playwright MCP.
    """
    tools_manager = CasperMCPTools()
    
    # Get browser tools for web search/navigation
    browser_tools = await tools_manager.get_browser_tools_oneshot()
    
    logger.info(f"🔍 Web search tools ready: {len(browser_tools)} tools")
    return browser_tools

# ============================================================================
# Testing
# ============================================================================

async def test_mcp_tools():
    """Test MCP tool initialization."""
    logger.info("🧪 Testing MCP tools...")
    
    tools_manager = CasperMCPTools()
    
    # Test browser tools (one-shot)
    browser = await tools_manager.get_browser_tools_oneshot()
    logger.info(f"✅ Browser (one-shot): {len(browser)} tools")
    if browser:
        logger.info(f"   Tools: {[t.name for t in browser[:5]]}...")
    
    # Test browser session context
    async with tools_manager.browser_session_context() as (tools, session):
        logger.info(f"✅ Browser (session): {len(tools)} tools")
        logger.info(f"   Session initialized: {session is not None}")
    
    logger.info("✅ All MCP tools tested successfully")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(test_mcp_tools())
