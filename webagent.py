import inspect
import json
import os
import base64
import asyncio
from pathlib import Path
from typing import Any, Dict, List, Tuple

import anthropic
from dotenv import load_dotenv
from playwright.async_api import async_playwright, Browser, BrowserContext, Page

load_dotenv()

claude_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

YOU_COLOR = "\u001b[94m"
ASSISTANT_COLOR = "\u001b[93m"
TOOL_COLOR = "\u001b[92m"
ERROR_COLOR = "\u001b[91m"
RESET_COLOR = "\u001b[0m"

# ── Global browser state ──────────────────────────────────────────────────────
_playwright = None
_browser: Browser = None
_context: BrowserContext = None
_page: Page = None

VIDEO_DIR = Path("./recordings")
SCREENSHOT_DIR = Path("./screenshots")
VIDEO_DIR.mkdir(exist_ok=True)
SCREENSHOT_DIR.mkdir(exist_ok=True)

# ── Browser lifecycle ─────────────────────────────────────────────────────────

async def ensure_browser():
    global _playwright, _browser, _context, _page
    if _browser is None:
        _playwright = await async_playwright().start()
        _browser = await _playwright.chromium.launch(headless=False)
        _context = await _browser.new_context(
            viewport={"width": 1280, "height": 800},
            record_video_dir=str(VIDEO_DIR),
            record_video_size={"width": 1280, "height": 800},
        )
        _page = await _context.new_page()
        print(f"{TOOL_COLOR}[browser]{RESET_COLOR} Chromium launched (headless=False, video recording ON)")

async def close_browser():
    global _playwright, _browser, _context, _page
    if _context:
        await _context.close()   # finalises video
    if _browser:
        await _browser.close()
    if _playwright:
        await _playwright.stop()
    _playwright = _browser = _context = _page = None
    print(f"{TOOL_COLOR}[browser]{RESET_COLOR} Closed. Video saved to {VIDEO_DIR}/")

# ── Tool implementations ──────────────────────────────────────────────────────

async def navigate_tool(url: str) -> Dict[str, Any]:
    """
    Navigate the browser to a given URL.
    :param url: The full URL to navigate to (include https://).
    :return: Current URL and page title after navigation.
    """
    await ensure_browser()
    await _page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    return {"url": _page.url, "title": await _page.title()}


async def click_tool(selector: str) -> Dict[str, Any]:
    """
    Click on an element identified by a CSS selector, XPath, or visible text.
    Prefix XPath with 'xpath=', text with 'text=', or provide a plain CSS selector.
    :param selector: Element selector (CSS, xpath=..., or text=...).
    :return: Confirmation with the selector used.
    """
    await ensure_browser()
    await _page.click(selector, timeout=10_000)
    return {"clicked": selector, "url_after": _page.url}


async def type_text_tool(selector: str, text: str, clear_first: bool = True) -> Dict[str, Any]:
    """
    Type text into an input element. Optionally clears the field first.
    :param selector: CSS/XPath/text selector for the input element.
    :param text: Text to type.
    :param clear_first: Whether to clear existing content before typing (default True).
    :return: Confirmation.
    """
    await ensure_browser()
    if clear_first:
        await _page.fill(selector, "")
    await _page.type(selector, text, delay=40)
    return {"typed": text, "into": selector}


async def fill_form_tool(fields: Dict[str, str]) -> Dict[str, Any]:
    """
    Fill multiple form fields at once. Each key is a CSS/text selector, value is the text to fill.
    :param fields: A dict mapping selector -> value for each field to fill.
    :return: Summary of filled fields.
    """
    await ensure_browser()
    results = []
    for selector, value in fields.items():
        await _page.fill(selector, value)
        results.append({"selector": selector, "value": value})
    return {"filled": results}


async def read_page_tool(include_html: bool = False) -> Dict[str, Any]:
    """
    Read the current page's visible text content and optionally its raw HTML.
    :param include_html: Whether to include the full page HTML (default False).
    :return: Page URL, title, visible text, and optionally HTML.
    """
    await ensure_browser()
    title = await _page.title()
    text = await _page.evaluate("() => document.body.innerText")
    result: Dict[str, Any] = {
        "url": _page.url,
        "title": title,
        "text": text[:6000],          # cap to avoid flooding context
        "text_truncated": len(text) > 6000,
    }
    if include_html:
        html = await _page.content()
        result["html"] = html[:8000]
        result["html_truncated"] = len(html) > 8000
    return result


async def screenshot_tool(filename: str = "") -> Dict[str, Any]:
    """
    Take a screenshot of the current page and save it to disk.
    :param filename: Optional file name (without path). Defaults to a timestamp name.
    :return: Path to the saved screenshot.
    """
    await ensure_browser()
    if not filename:
        import time
        filename = f"screenshot_{int(time.time())}.png"
    path = SCREENSHOT_DIR / filename
    await _page.screenshot(path=str(path), full_page=True)
    return {"saved_to": str(path)}


async def scroll_tool(direction: str = "down", amount: int = 500) -> Dict[str, Any]:
    """
    Scroll the page up or down by a given pixel amount.
    :param direction: 'up' or 'down'.
    :param amount: Pixels to scroll (default 500).
    :return: Scroll direction and amount.
    """
    await ensure_browser()
    delta = amount if direction == "down" else -amount
    await _page.evaluate(f"window.scrollBy(0, {delta})")
    return {"scrolled": direction, "pixels": amount}


# ── Tool registry ─────────────────────────────────────────────────────────────

TOOL_REGISTRY = {
    "navigate":    navigate_tool,
    "click":       click_tool,
    "type_text":   type_text_tool,
    "fill_form":   fill_form_tool,
    "read_page":   read_page_tool,
    "screenshot":  screenshot_tool,
    "scroll":      scroll_tool,
}

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are a web agent that controls a real Chromium browser to complete tasks.
You have access to the following tools:

{tool_list_repr}

RULES:
- To use a tool, reply with EXACTLY ONE line: tool: TOOL_NAME({{"arg": "value"}})
- Use compact single-line JSON with double quotes inside the parentheses.
- After you receive a tool_result(...) message, continue the task.
- You may chain multiple tool calls (one per turn) to complete multi-step tasks.
- Prefer text= selectors for clicking visible buttons/links (e.g. text=Sign in).
- Use CSS selectors for form inputs (e.g. input[name="email"]).
- If no tool is needed, respond normally with your findings or a summary.
- When a task is complete, summarise what you did and what you found.
"""

def get_tool_str_representation(tool_name: str) -> str:
    tool = TOOL_REGISTRY[tool_name]
    sig = inspect.signature(tool)
    # Remove the implicit 'self' or async wrapper noise
    return (
        f"\n    Name: {tool_name}"
        f"\n    Description: {inspect.cleandoc(tool.__doc__ or '')}"
        f"\n    Signature: {sig}\n"
    )

def get_full_system_prompt() -> str:
    tool_str_repr = ""
    for name in TOOL_REGISTRY:
        tool_str_repr += "TOOL\n===" + get_tool_str_representation(name)
        tool_str_repr += f"\n{'='*15}\n"
    return SYSTEM_PROMPT.format(tool_list_repr=tool_str_repr)

# ── Tool invocation parsing ───────────────────────────────────────────────────

def extract_tool_invocations(text: str) -> List[Tuple[str, Dict[str, Any]]]:
    invocations = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("tool:"):
            continue
        try:
            after = line[len("tool:"):].strip()
            name, rest = after.split("(", 1)
            name = name.strip()
            if not rest.endswith(")"):
                continue
            json_str = rest[:-1].strip()
            args = json.loads(json_str)
            invocations.append((name, args))
        except Exception:
            continue
    return invocations

# ── LLM call ──────────────────────────────────────────────────────────────────

def execute_llm_call(conversation: List[Dict[str, str]]) -> str:
    system_content = ""
    messages = []
    for msg in conversation:
        if msg["role"] == "system":
            system_content = msg["content"]
        else:
            messages.append(msg)
    response = claude_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2000,
        system=system_content,
        messages=messages,
    )
    return response.content[0].text

# ── Tool dispatcher ───────────────────────────────────────────────────────────

async def dispatch_tool(name: str, args: Dict[str, Any]) -> Any:
    tool = TOOL_REGISTRY.get(name)
    if tool is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return await tool(**args)
    except Exception as e:
        return {"error": str(e)}

# ── Main agent loop ───────────────────────────────────────────────────────────

async def run_web_agent_loop():
    print(f"\n{TOOL_COLOR}Web Agent Harness{RESET_COLOR} — Playwright + Claude")
    print("Type your task. Type 'quit' or press Ctrl-C to exit.\n")

    conversation = [{"role": "system", "content": get_full_system_prompt()}]

    try:
        while True:
            try:
                user_input = input(f"{YOU_COLOR}You:{RESET_COLOR} ").strip()
            except (KeyboardInterrupt, EOFError):
                break

            if user_input.lower() in {"quit", "exit", "q"}:
                break
            if not user_input:
                continue

            conversation.append({"role": "user", "content": user_input})

            # Inner loop: keep calling LLM until no more tool calls
            while True:
                assistant_response = execute_llm_call(conversation)
                tool_invocations = extract_tool_invocations(assistant_response)

                if not tool_invocations:
                    print(f"\n{ASSISTANT_COLOR}Assistant:{RESET_COLOR} {assistant_response}\n")
                    conversation.append({"role": "assistant", "content": assistant_response})
                    break

                # Show the raw tool call line to the user
                for line in assistant_response.splitlines():
                    if line.strip().startswith("tool:"):
                        print(f"{TOOL_COLOR}[tool call]{RESET_COLOR} {line.strip()}")

                # Execute all tool calls in this response
                for name, args in tool_invocations:
                    result = await dispatch_tool(name, args)
                    result_str = json.dumps(result)
                    print(f"{TOOL_COLOR}[tool result]{RESET_COLOR} {result_str[:300]}{'...' if len(result_str) > 300 else ''}")

                    # Append assistant message + tool result to conversation
                    conversation.append({"role": "assistant", "content": assistant_response})
                    conversation.append({
                        "role": "user",
                        "content": f"tool_result({result_str})",
                    })
    finally:
        await close_browser()


if __name__ == "__main__":
    asyncio.run(run_web_agent_loop())