"""Test RSS MCP Server integration."""

import asyncio
import logging
from mcp_tools import create_rss_workbench

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

async def test_rss_workbench():
    """Test RSS workbench initialization and get_feed tool."""
    logger.info("🧪 Testing RSS MCP workbench...")
    
    try:
        # Create and start workbench
        logger.info("Creating RSS workbench...")
        workbench = await create_rss_workbench()
        
        logger.info("Starting RSS workbench...")
        await workbench.start()
        
        # List tools
        tools = await workbench.list_tools()
        logger.info(f"✅ RSS workbench ready with {len(tools)} tool(s)")
        
        for tool in tools:
            logger.info(f"  - {tool.get('name', 'unknown')}: {tool.get('description', 'no description')[:100]}...")
        
        # Test get_feed with a simple RSS feed
        logger.info("\n🧪 Testing get_feed with BBC News RSS...")
        try:
            # BBC News RSS feed
            result = await workbench.call_tool(
                "get_feed",
                {
                    "url": "http://feeds.bbci.co.uk/news/rss.xml",
                    "count": 3
                }
            )
            logger.info(f"✅ Successfully fetched BBC News feed!")
            logger.info(f"Result preview: {str(result)[:500]}...")
        except Exception as e:
            logger.error(f"❌ Failed to fetch BBC feed: {e}")
        
        # Test with RSSHub format
        logger.info("\n🧪 Testing get_feed with RSSHub format...")
        try:
            result = await workbench.call_tool(
                "get_feed",
                {
                    "url": "rsshub://bbc/news",
                    "count": 3
                }
            )
            logger.info(f"✅ Successfully fetched via RSSHub!")
            logger.info(f"Result preview: {str(result)[:500]}...")
        except Exception as e:
            logger.error(f"❌ Failed to fetch via RSSHub: {e}")
        
        # Stop workbench
        logger.info("\nStopping RSS workbench...")
        await workbench.stop()
        logger.info("✅ RSS workbench stopped")
        
        logger.info("\n✅ RSS MCP test completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ RSS MCP test failed: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    asyncio.run(test_rss_workbench())
