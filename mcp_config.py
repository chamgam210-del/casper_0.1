"""MCP tool server configurations for Casper."""

import os
from pathlib import Path
from autogen_ext.tools.mcp import StdioServerParams
from typing import Optional

# ============================================================================
# Browser Automation (Playwright) - Using npx since uvx doesn't work well
# ============================================================================

PLAYWRIGHT_PARAMS = StdioServerParams(
    command="npx",
    args=["-y", "@playwright/mcp@latest"],
    read_timeout_seconds=120,  # Browser operations can be slow
)

# Note: We tried uvx but it doesn't handle @scoped/packages correctly
# If you prefer Python tools only, you can install playwright-mcp via pip
# when it becomes available, but npx is the recommended approach for now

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
