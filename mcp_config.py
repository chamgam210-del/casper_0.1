"""MCP tool server configurations for Casper."""

import os
from pathlib import Path
from autogen_ext.tools.mcp import StdioServerParams
from typing import Optional

# ============================================================================
# Browser Automation (Playwright) - Using uvx for Python environment
# ============================================================================

PLAYWRIGHT_PARAMS = StdioServerParams(
    command="uvx",
    args=["--from", "@playwright/mcp", "playwright-mcp"],
    read_timeout_seconds=120,  # Browser operations can be slow
)

# Alternative if you have npx installed:
# PLAYWRIGHT_PARAMS = StdioServerParams(
#     command="npx",
#     args=["@playwright/mcp@latest"],
#     read_timeout_seconds=120,
# )

# ============================================================================
# Web Content Fetching (lightweight alternative)
# ============================================================================

FETCH_PARAMS = StdioServerParams(
    command="uvx",
    args=["mcp-server-fetch"],
    read_timeout_seconds=30,
)

# ============================================================================
# Configuration Helpers
# ============================================================================

def get_playwright_headless() -> bool:
    """Check if browser should run in headless mode."""
    return os.getenv("PLAYWRIGHT_HEADLESS", "true").lower() == "true"

def get_playwright_timeout() -> int:
    """Get browser timeout in seconds."""
    return int(os.getenv("PLAYWRIGHT_TIMEOUT", "120"))
