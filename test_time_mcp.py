#!/usr/bin/env python3
"""
Test Time MCP Server integration.
"""
import asyncio
import logging
from mcp_tools import create_time_workbench

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_time_workbench():
    """Test time workbench creation and tool listing."""
    logger.info("🧪 Testing Time MCP workbench...")
    
    try:
        # Create time workbench
        logger.info("Creating time workbench...")
        workbench = await create_time_workbench()
        
        # Start workbench
        logger.info("Starting workbench...")
        await workbench.start()
        
        # List tools
        tools = await workbench.list_tools()
        logger.info(f"✅ Time workbench ready with {len(tools)} tools")
        
        for tool in tools:
            logger.info(f"  - {tool.get('name', 'unknown')}: {tool.get('description', 'no description')}")
        
        # Stop workbench
        logger.info("Stopping workbench...")
        await workbench.stop()
        
        logger.info("✅ Test completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Test failed: {e}", exc_info=True)

if __name__ == "__main__":
    asyncio.run(test_time_workbench())
