"""MCP tool initialization and management for Casper."""

import asyncio
import logging
from typing import Optional
from contextlib import asynccontextmanager

from autogen_ext.tools.mcp import McpWorkbench

from mcp_config import get_playwright_params, FETCH_PARAMS, TIME_PARAMS

logger = logging.getLogger(__name__)

# ============================================================================
# MCP Workbench Manager
# ============================================================================

class CasperMCPTools:
    """
    Manages MCP workbench integrations for Casper agents.
    
    Uses McpWorkbench pattern (recommended by AutoGen) for better:
    - Session lifecycle management
    - Resource cleanup
    - Support for multiple MCP servers
    - Integration with AssistantAgent via workbench parameter
    """
    
    def __init__(self):
        self._browser_workbench: Optional[McpWorkbench] = None
        self._fetch_workbench: Optional[McpWorkbench] = None
        self._time_workbench: Optional[McpWorkbench] = None
    
    # ------------------------------------------------------------------------
    # Browser Automation (Playwright)
    # ------------------------------------------------------------------------
    
    @asynccontextmanager
    async def browser_workbench(self):
        """
        Context manager for Playwright browser automation workbench.
        
        This provides a persistent MCP session that maintains browser state
        across multiple tool calls. Perfect for complex browsing tasks.
        
        Usage:
            async with tools.browser_workbench() as workbench:
                agent = AssistantAgent("browser", workbench=workbench, ...)
                await agent.run(task="Search and navigate multiple pages")
        
        Returns:
            McpWorkbench: Workbench with all Playwright browser tools
        """
        logger.info("🌐 Initializing Playwright browser workbench...")
        
        try:
            playwright_params = get_playwright_params()
            
            async with McpWorkbench(server_params=playwright_params) as workbench:
                # Workbench automatically handles session start/stop
                tools = await workbench.list_tools()
                
                logger.info(f"✅ Browser workbench ready with {len(tools)} tools")
                logger.debug(f"Available tools: {[t['name'] for t in tools]}")
                
                yield workbench
                
        except Exception as e:
            logger.error(f"❌ Failed to initialize browser workbench: {e}")
            raise
    
    async def create_browser_workbench(self) -> McpWorkbench:
        """
        Create a browser workbench for long-lived usage.
        
        IMPORTANT: Caller is responsible for calling workbench.start() 
        and workbench.stop() to manage lifecycle.
        
        Returns:
            McpWorkbench: Unstarted workbench instance
        """
        logger.info("🌐 Creating Playwright browser workbench...")
        
        try:
            playwright_params = get_playwright_params()
            workbench = McpWorkbench(server_params=playwright_params)
            
            logger.info("✅ Browser workbench created (not started)")
            return workbench
            
        except Exception as e:
            logger.error(f"❌ Failed to create browser workbench: {e}")
            raise
    
    # ------------------------------------------------------------------------
    # Web Content Fetching
    # ------------------------------------------------------------------------
    
    @asynccontextmanager
    async def fetch_workbench(self):
        """
        Context manager for lightweight HTTP fetch workbench.
        
        Provides simple HTTP fetching without full browser automation.
        Use this for faster content retrieval when JavaScript isn't needed.
        
        Returns:
            McpWorkbench: Workbench with fetch tools
        """
        logger.info("📡 Initializing fetch workbench...")
        
        try:
            async with McpWorkbench(server_params=FETCH_PARAMS) as workbench:
                tools = await workbench.list_tools()
                
                logger.info(f"✅ Fetch workbench ready with {len(tools)} tools")
                logger.debug(f"Available tools: {[t['name'] for t in tools]}")
                
                yield workbench
                
        except Exception as e:
            logger.error(f"❌ Failed to initialize fetch workbench: {e}")
            raise
    
    # ------------------------------------------------------------------------
    # Time and Timezone Tools
    # ------------------------------------------------------------------------
    
    @asynccontextmanager
    async def time_workbench(self):
        """
        Context manager for time and timezone conversion workbench.
        
        Provides current time and timezone conversion capabilities.
        Useful for agents that need to be aware of current date/time.
        
        Returns:
            McpWorkbench: Workbench with time tools
        """
        logger.info("🕐 Initializing time workbench...")
        
        try:
            async with McpWorkbench(server_params=TIME_PARAMS) as workbench:
                tools = await workbench.list_tools()
                
                logger.info(f"✅ Time workbench ready with {len(tools)} tools")
                logger.debug(f"Available tools: {[t['name'] for t in tools]}")
                
                yield workbench
                
        except Exception as e:
            logger.error(f"❌ Failed to initialize time workbench: {e}")
            raise
    
    async def create_time_workbench(self) -> McpWorkbench:
        """
        Create time workbench (standalone, needs manual start/stop).
        
        Returns:
            McpWorkbench: Time tools workbench (not started)
        """
        logger.info("🕐 Creating time workbench...")
        
        try:
            workbench = McpWorkbench(server_params=TIME_PARAMS)
            
            logger.info("✅ Time workbench created (not started)")
            return workbench
            
        except Exception as e:
            logger.error(f"❌ Failed to create time workbench: {e}")
            raise

# ============================================================================
# Convenience Functions
# ============================================================================

async def create_web_search_workbench() -> McpWorkbench:
    """
    Create a workbench suitable for web search and browsing.
    
    Returns a Playwright browser workbench that needs to be started
    with workbench.start() and stopped with workbench.stop().
    
    Returns:
        McpWorkbench: Browser automation workbench (not started)
    """
    tools_manager = CasperMCPTools()
    workbench = await tools_manager.create_browser_workbench()
    
    logger.info("🔍 Web search workbench created")
    return workbench

async def create_time_workbench() -> McpWorkbench:
    """
    Create a workbench for time and timezone operations.
    
    Provides tools:
    - get_current_time: Get current time in any timezone
    - convert_time: Convert time between timezones
    
    Returns a time workbench that needs to be started with 
    workbench.start() and stopped with workbench.stop().
    
    Returns:
        McpWorkbench: Time MCP workbench (not started)
    """
    tools_manager = CasperMCPTools()
    workbench = await tools_manager.create_time_workbench()
    
    logger.info("🕐 Time workbench created")
    return workbench

# ============================================================================
# Testing
# ============================================================================

async def test_mcp_workbenches():
    """Test MCP workbench initialization."""
    logger.info("🧪 Testing MCP workbenches...")
    
    tools_manager = CasperMCPTools()
    
    # Test browser workbench (context manager)
    logger.info("Testing browser workbench...")
    try:
        async with tools_manager.browser_workbench() as workbench:
            tools = await workbench.list_tools()
            logger.info(f"✅ Browser workbench: {len(tools)} tools available")
            if tools:
                logger.info(f"   Sample tools: {[t['name'] for t in tools[:5]]}...")
    except Exception as e:
        logger.error(f"❌ Browser workbench test failed: {e}")
    
    # Test fetch workbench
    logger.info("Testing fetch workbench...")
    try:
        async with tools_manager.fetch_workbench() as workbench:
            tools = await workbench.list_tools()
            logger.info(f"✅ Fetch workbench: {len(tools)} tools available")
    except Exception as e:
        logger.error(f"❌ Fetch workbench test failed: {e}")
    
    # Test convenience function
    logger.info("Testing web search workbench creation...")
    try:
        workbench = await create_web_search_workbench()
        await workbench.start()
        tools = await workbench.list_tools()
        logger.info(f"✅ Web search workbench: {len(tools)} tools available")
        await workbench.stop()
    except Exception as e:
        logger.error(f"❌ Web search workbench test failed: {e}")
    
    logger.info("✅ All MCP workbench tests completed")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(test_mcp_workbenches())

