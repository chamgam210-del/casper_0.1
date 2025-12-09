"""MCP tool server configurations for Casper."""

import os
from pathlib import Path
from autogen_ext.tools.mcp import StdioServerParams
from typing import Optional

# ============================================================================
# Browser Automation (Playwright) - Using npx since uvx doesn't work well
# ============================================================================

def get_playwright_params() -> StdioServerParams:
    """Get Playwright MCP server parameters with environment-based configuration."""
    headless_env = os.getenv("PLAYWRIGHT_HEADLESS", "true").lower()
    headless = headless_env == "true"
    
    # Setup output directory for screenshots and traces
    output_dir = Path(__file__).parent / "browser_output"
    output_dir.mkdir(exist_ok=True)
    
    # Build args list
    # Note: On ARM64 (Raspberry Pi), use chromium channel since chrome isn't supported
    args = ["-y", "@playwright/mcp@latest"]
    
    # Add browser channel for ARM64 compatibility
    args.extend(["--browser", "chromium"])
    
    # Add headless flag - only when true, omit when false (default is headed)
    if headless:
        args.append("--headless")
    # When headless=false, omit the flag to run in headed mode (shows browser window)
    
    # Efficiency parameters to reduce token usage from page snapshots
    args.extend([
        "--caps", "vision",               # Enable vision/screenshot capabilities
        "--image-responses", "allow",     # Allow images for screenshot support
        "--viewport-size", "1920x1080",   # Full desktop viewport to see more content
        "--timeout-action", "30000",      # 30s action timeout (clicks, fills, etc.) - increased for slow interactive elements
        "--timeout-navigation", "120000", # 120s navigation timeout (complex sites need time)
        "--isolated",                     # In-memory profile, no disk persistence
        "--output-dir", str(output_dir)   # Save screenshots and traces here
    ])
    
    # Pass full environment including DISPLAY for headed mode
    # This is crucial for X11/Wayland GUI rendering
    env = dict(os.environ)  # Copy all environment variables
    if not headless and "DISPLAY" not in env:
        env["DISPLAY"] = ":0"  # Fallback display
    
    return StdioServerParams(
        command="npx",
        args=args,
        env=env,  # Pass full environment
        read_timeout_seconds=180,  # 3 minutes for very slow browser operations
    )

# Default params (for backwards compatibility)
PLAYWRIGHT_PARAMS = get_playwright_params()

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
