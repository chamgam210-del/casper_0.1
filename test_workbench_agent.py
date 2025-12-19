"""Test AssistantAgent with McpWorkbench integration."""

import asyncio
import logging
import os
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

from mcp_tools import create_web_search_workbench

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_web_searcher_agent():
    """Test web searcher agent with MCP workbench."""
    
    # Load environment
    load_dotenv()
    
    logger.info("=" * 80)
    logger.info("Testing Web Searcher Agent with MCP Workbench")
    logger.info("=" * 80)
    
    # Create workbench
    logger.info("Creating browser workbench...")
    workbench = await create_web_search_workbench()
    
    try:
        # Start the workbench
        logger.info("Starting workbench...")
        await workbench.start()
        
        # List available tools
        tools = await workbench.list_tools()
        logger.info(f"✅ Workbench has {len(tools)} tools")
        logger.info(f"Tools: {[t['name'] for t in tools]}")
        
        # Create agent with workbench
        logger.info("Creating AssistantAgent with workbench...")
        model_client = OpenAIChatCompletionClient(model="gpt-4o-mini")
        
        agent = AssistantAgent(
            "web_searcher",
            model_client=model_client,
            workbench=workbench,
            system_message="""You are a web browsing assistant. Use your browser tools to:
            1. Navigate to websites
            2. Extract information
            3. Report what you find
            
            Be specific about which tools you use."""
        )
        
        # Test simple task
        logger.info("=" * 80)
        logger.info("Running agent task...")
        logger.info("=" * 80)
        
        result = await agent.run(
            task="Navigate to https://www.example.com and tell me what you see on the page."
        )
        
        logger.info("=" * 80)
        logger.info("Agent response:")
        logger.info("=" * 80)
        for msg in result.messages:
            logger.info(f"[{msg.source}]: {msg.content[:200]}...")
        
        logger.info("=" * 80)
        logger.info("✅ Test completed successfully!")
        logger.info("=" * 80)
        
    finally:
        # Cleanup
        logger.info("Stopping workbench...")
        await workbench.stop()
        logger.info("✅ Workbench stopped")

if __name__ == "__main__":
    asyncio.run(test_web_searcher_agent())
