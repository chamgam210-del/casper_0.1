# MCP Playwright Setup Guide

This guide covers setting up Model Context Protocol (MCP) Playwright tools for Casper's web browsing and search capabilities.

## What is MCP Playwright?

Playwright MCP is a browser automation server that gives Casper agents the ability to:
- Navigate websites
- Search on Google, DuckDuckGo, etc.
- Click links and buttons
- Fill out forms
- Extract information from web pages
- Handle JavaScript-heavy sites

**Key Advantage:** Uses accessibility tree (structured data), not screenshots - no vision models needed!

## Prerequisites

- **Python 3.12+** (already installed)
- **Node.js 18+** (optional - for npx, but we use uvx)
- **UV package manager** (already installed)

## Installation

### 1. Install MCP Dependencies

Update your Python dependencies to include MCP support:

```bash
# Install/update dependencies with MCP support
uv sync
```

This installs `autogen-ext[mcp]` which includes the MCP client libraries.

### 2. Install Playwright MCP Server

We use `uvx` (Python-based) instead of `npx` since Casper is Python-based:

```bash
# Install Playwright MCP via uvx
uvx --from @playwright/mcp playwright-mcp --help
```

**Alternative with npx (if you have Node.js):**
```bash
npx @playwright/mcp@latest --help
```

### 3. Install Browser Binaries

Playwright needs browser binaries to run:

```bash
# Install Chromium (recommended for headless browsing)
uvx playwright install chromium

# Or install all browsers (Chrome, Firefox, WebKit)
uvx playwright install
```

### 4. Test Installation

```bash
# Test that Playwright MCP is working
uv run python mcp_tools.py
```

Expected output:
```
🧪 Testing MCP tools...
🌐 Creating one-shot browser tools...
✅ Browser (one-shot): 15 tools
🌐 Initializing Playwright browser session...
✅ Browser (session): 15 tools
   Session initialized: True
✅ All MCP tools tested successfully
```

## Configuration

### Environment Variables

Edit your `.env` file:

```bash
# Run browser in headless mode (no window)
PLAYWRIGHT_HEADLESS=true

# Browser timeout in seconds
PLAYWRIGHT_TIMEOUT=120
```

### Headless vs Headful Mode

**Headless (default):** Browser runs in background, no window
- Faster
- Less resource usage
- Good for production

**Headful:** Browser window visible
- Useful for debugging
- See what the agent is doing
- Set `PLAYWRIGHT_HEADLESS=false`

## Usage

### In Casper Agents

The web searcher agent is automatically initialized with Playwright tools:

```python
# In agent_router.py, web_searcher is created with browser tools
self.web_searcher = AssistantAgent(
    "web_searcher",
    tools=web_tools,  # Playwright browser automation tools
    ...
)
```

### Available Playwright Tools

The agent gets ~15 browser automation tools:

- **Navigation**
  - `playwright_navigate` - Go to URL
  - `playwright_go_back` - Browser back button
  - `playwright_go_forward` - Browser forward button
  - `playwright_reload` - Reload page

- **Interaction**
  - `playwright_click` - Click elements
  - `playwright_fill` - Fill form fields
  - `playwright_type` - Type text
  - `playwright_press` - Press keys
  - `playwright_select_option` - Select dropdown options

- **Data Extraction**
  - `playwright_get_text` - Extract text content
  - `playwright_get_attribute` - Get element attributes
  - `playwright_evaluate` - Run JavaScript

- **Utilities**
  - `playwright_screenshot` - Capture screenshots
  - `playwright_pdf` - Generate PDF (if --caps=pdf enabled)
  - `playwright_wait_for_selector` - Wait for elements

## Example Interactions

Once set up, Casper can handle requests like:

**Web Search:**
```
User: "Search Google for the best Python tutorials"
Casper: [Uses web_searcher to navigate google.com, search, extract results]
```

**Information Extraction:**
```
User: "Go to python.org and tell me about the latest Python version"
Casper: [Navigates to python.org, extracts version info]
```

**Form Automation:**
```
User: "Search DuckDuckGo for news about AI"
Casper: [Goes to duckduckgo.com, fills search form, clicks search]
```

## Troubleshooting

### "playwright-mcp: command not found"

Make sure uvx can find the package:
```bash
uvx --from @playwright/mcp playwright-mcp --help
```

If that fails, install Node.js and use npx instead:
```bash
npx @playwright/mcp@latest --help
```

### "Failed to initialize web searcher"

Check the logs for specific errors:
```bash
uv run python mcp_tools.py
```

Common fixes:
1. Install browser binaries: `uvx playwright install chromium`
2. Check MCP dependencies: `uv sync`
3. Try headful mode: `PLAYWRIGHT_HEADLESS=false`

### "Browser timeout"

Increase timeout in `.env`:
```bash
PLAYWRIGHT_TIMEOUT=180  # 3 minutes
```

### ImportError: "autogen_ext.tools.mcp"

Reinstall with MCP support:
```bash
uv sync --force
```

Or manually:
```bash
uv pip install -U "autogen-ext[mcp]"
```

### Browser crashes or hangs

1. **Kill existing browsers:**
   ```bash
   pkill -f chromium
   pkill -f playwright
   ```

2. **Clear browser cache:**
   ```bash
   rm -rf ~/.cache/ms-playwright/
   uvx playwright install chromium
   ```

3. **Use different browser:**
   Edit `mcp_config.py` and try Firefox:
   ```python
   args=["@playwright/mcp@latest", "--browser=firefox"]
   ```

## Advanced Configuration

### Persistent Browser Profile

To maintain login sessions across interactions:

```python
# In mcp_config.py
PLAYWRIGHT_PARAMS = StdioServerParams(
    command="uvx",
    args=[
        "--from", "@playwright/mcp", "playwright-mcp",
        "--user-data-dir=/path/to/profile"  # Persistent profile
    ],
    read_timeout_seconds=120,
)
```

### Custom Browser Settings

```python
# In mcp_config.py
PLAYWRIGHT_PARAMS = StdioServerParams(
    command="uvx",
    args=[
        "--from", "@playwright/mcp", "playwright-mcp",
        "--browser=chromium",
        "--viewport-size=1920x1080",
        "--user-agent=CustomAgent/1.0",
        "--ignore-https-errors",  # Useful for local dev
    ],
    read_timeout_seconds=120,
)
```

### Enable Vision Capabilities

For screenshot-based analysis:

```python
args=[
    "--from", "@playwright/mcp", "playwright-mcp",
    "--caps=vision"  # Enable vision capabilities
]
```

### Save Session Traces

For debugging:

```python
args=[
    "--from", "@playwright/mcp", "playwright-mcp",
    "--save-trace",  # Save Playwright traces
    "--output-dir=/tmp/playwright-traces"
]
```

## Security Considerations

### Allowed Origins

Restrict which sites can be accessed:

```python
args=[
    "--from", "@playwright/mcp", "playwright-mcp",
    "--allowed-origins=https://google.com;https://wikipedia.org"
]
```

### Blocked Origins

Block specific sites:

```python
args=[
    "--from", "@playwright/mcp", "playwright-mcp",
    "--blocked-origins=https://ads.example.com;https://tracking.com"
]
```

### Disable Service Workers

Prevent tracking:

```python
args=[
    "--from", "@playwright/mcp", "playwright-mcp",
    "--block-service-workers"
]
```

## Performance Tips

1. **Use headless mode** for better performance
2. **Increase timeout** for slow connections
3. **Clear browser cache** periodically
4. **Use specific selectors** (data-testid) for faster element location
5. **Reuse browser sessions** when possible (use context manager)

## Next Steps

1. **Test the setup:**
   ```bash
   uv run python mcp_tools.py
   ```

2. **Run Casper with MCP:**
   ```bash
   uv run python casper_main.py dev
   ```

3. **Try a web search:**
   - "Search Google for Python tutorials"
   - "Go to Wikipedia and tell me about Python programming"

4. **Monitor the logs** to see Playwright in action

## References

- [Playwright MCP Documentation](https://github.com/microsoft/playwright/tree/main/packages/mcp)
- [Playwright Documentation](https://playwright.dev/)
- [MCP Protocol Spec](https://modelcontextprotocol.io/)
- [AutoGen MCP Integration](https://microsoft.github.io/autogen/docs/topics/mcp/)

## Support

If you encounter issues:
1. Check logs: `uv run python mcp_tools.py`
2. Try headful mode: `PLAYWRIGHT_HEADLESS=false`
3. Reinstall browsers: `uvx playwright install --force chromium`
4. Check AutoGen version: `uv pip list | grep autogen`
