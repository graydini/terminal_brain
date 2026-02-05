"""Decorator-based tool system.
Each tool is defined with a decorator that includes its schema and metadata.
"""

import subprocess
import shlex
import time
import inspect
import os
import json
from typing import Dict, Any, Callable, Optional
import functools
import warnings
# Suppress noisy runtime warning emitted by duckduckgo_search about package rename
warnings.filterwarnings('ignore', message=r'.*renamed.*ddgs.*')

# Local debug flag (set by env or tests may set context['verbose'])
DEBUG = False

# Global registry for tools
TOOL_REGISTRY = {}


def tool(name: str, description: str, parameters=None, examples: list = None, usage: str = ""):
    """Decorator to register a tool with its metadata and schema."""
    def decorator(func):
        # Generate schema from function signature and decorator parameters
        schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": []
                }
            }
        }

        if parameters is not None:
            schema['function']['parameters'] = parameters
        else:
            # Add parameters from function signature
            sig = inspect.signature(func)
            for param_name, param in sig.parameters.items():
                if param_name in ['args', 'context', 'execute']:
                    continue

                param_type = "string"  # Default type
                if param.annotation != inspect.Parameter.empty:
                    if param.annotation == int:
                        param_type = "integer"
                    elif param.annotation == bool:
                        param_type = "boolean"
                    elif param.annotation == float:
                        param_type = "number"

                schema['function']['parameters']['properties'][param_name] = {
                    "type": param_type,
                    "description": param.annotation.__doc__ if hasattr(param.annotation, '__doc__') else ""
                }

                if param.default == inspect.Parameter.empty:
                    schema['function']['parameters']['required'].append(param_name)

        # Register the tool
        TOOL_REGISTRY[name] = {
            'name': name,
            'description': description,
            'examples': examples or [],
            'usage': usage,
            'schema': schema,
            'handler': func
        }

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper
    return decorator


def get_all_tools():
    """Returns all registered tools in the format expected by the tool selector."""
    return list(TOOL_REGISTRY.values())


def get_tool_handler(name: str):
    """Returns the handler function for a tool by name."""
    return TOOL_REGISTRY.get(name, {}).get('handler')


# Example tools using the new decorator system
@tool(
    name="request_tools",
    description="Request additional tools needed for the task by describing what you need.",
    examples=[
        "request_tools({'description': 'I need tools to manage Docker containers'})"
    ],
    usage="Use this when you need capabilities not available in the current toolset"
)
def request_tools(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    """Request additional tools by returning selected tool names using context['select_tools'] callback.

    Important: When calling this tool, the agent should provide exactly one argument: `{'description': '<brief description>'}`. The description should be a short sentence describing the capability required (for example: "External LLM for advanced reasoning", or "Tool to access remote URL and download data"). the tool selector will decide which tools to add based on this description.
    """
    description = args.get('description', '')
    select_fn = context.get('select_tools')
    if not select_fn:
        return {'action': 'error', 'message': 'Tool selector not available in context.'}

    selected = select_fn(description)
    return {
        'action': 'add_tools',
        'selected': selected,
        'message': f'Selected tools: {selected}'
    }


@tool(
    name="run_command",
    description="Execute a bash command on the system.",
    examples=[
        "run_command({'command': 'ls -la'})",
        "run_command({'command': 'echo Hello World'})"
    ],
    usage="Use this to run any shell command. The command will be executed in the current environment."
)
def run_command(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    cmd = args.get('command', '')
    if not cmd:
        return {'action': 'error', 'message': 'No command provided.'}

    if not execute:
        return {'action': 'propose', 'proposal': cmd}

    # Execute in tmux pane if TMUX_TARGET provided, otherwise run locally
    tmux_target = context.get('tmux_target')
    if tmux_target:
        # Prefer using the repository virtualenv for Python-related invocations that are
        # sent to an interactive pane so that user-facing commands run in the same venv.
        repo_root = os.path.dirname(__file__)
        venv_bin = os.path.join(repo_root, '.venv', 'bin')
        venv_python = os.path.join(venv_bin, 'python3')

        def _rewrite_for_venv(c: str) -> str:
            try:
                parts = shlex.split(c)
            except Exception:
                return c
            if not parts:
                return c
            head = parts[0]
            if head in ('python', 'python3'):
                parts[0] = venv_python
                return ' '.join(shlex.quote(p) for p in parts)
            if head in ('pip', 'pip3'):
                parts[0] = os.path.join(venv_bin, 'pip')
                return ' '.join(shlex.quote(p) for p in parts)
            if head == 'pytest':
                return ' '.join([shlex.quote(os.path.join(venv_bin, 'pytest'))] + [shlex.quote(p) for p in parts[1:]])
            return c

        send_cmd = _rewrite_for_venv(cmd)
        subprocess.run(["tmux", "send-keys", "-t", tmux_target, send_cmd, "Enter"])
        # Allow time for command to run and output
        time.sleep(0.5)
        get_tmux_output = context.get('get_tmux_output')
        output = get_tmux_output() if get_tmux_output else ''
    else:
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        output = res.stdout + res.stderr

    return {'action': 'result', 'output': output}


@tool(
    name="curl_request",
    description="Make an HTTP request using curl.",
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The URL to request."
            },
            "method": {
                "type": "string",
                "description": "HTTP method (GET, POST, etc.)."
            },
            "data": {
                "type": "string",
                "description": "Data to send with POST requests."
            }
        },
        "required": ["url"]
    },
    examples=[
        "curl_request({'url': 'https://api.example.com/data', 'method': 'GET'})",
        "curl_request({'url': 'https://api.example.com/data', 'method': 'POST', 'data': '{\"key\": \"value\"}'})"
    ],
    usage="Use this to make HTTP requests to web services and APIs."
)
def curl_request(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    url = args.get('url')
    if not url:
        return {'action': 'error', 'message': 'No URL provided.'}
    method = args.get('method', 'GET').upper()
    data = args.get('data', None)

    cmd = f"curl -s -X {method} '{url}'"
    if data:
        cmd += f" -d '{shlex.quote(str(data))}'"

    if not execute:
        return {'action': 'propose', 'proposal': cmd}

    # Execute and return output
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    output = res.stdout + res.stderr
    return {'action': 'result', 'output': output}


# New tools
@tool(
    name="list_dir",
    description="List files in a directory using 'ls -la'.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "The directory path to list."
            }
        },
        "required": []
    },
    examples=[
        "list_dir({'path': '.'})",
        "list_dir({'path': '/tmp'})"
    ],
    usage="Use this to get directory listings."
)
def list_dir(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    path = args.get('path', '.')
    cmd = ['ls', '-la', path]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        output = res.stdout + res.stderr
    except Exception as e:
        return {'action': 'error', 'message': str(e)}
    # Return result even when execute=False so tests can run without interactive confirmation
    return {'action': 'result', 'output': output}


@tool(
    name="read_file",
    description="Read the contents of a local file (limited to 10000 chars).",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "The file path to read."
            }
        },
        "required": ["path"]
    },
    examples=[
        "read_file({'path': '/etc/hosts'})"
    ],
    usage="Use this to read small text files from the filesystem."
)
def read_file(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    path = args.get('path')
    if not path:
        return {'action': 'error', 'message': 'No path provided.'}
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            data = f.read(10000)
        return {'action': 'result', 'output': data}
    except Exception as e:
        return {'action': 'error', 'message': str(e)}


@tool(
    name="get_time_api",
    description="Fetch the current time from worldtimeapi.org.",
    examples=[
        "get_time_api({})"
    ],
    usage="Use this to fetch current time info over HTTP."
)
def get_time_api(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    url = 'https://worldtimeapi.org/api/ip'
    cmd = f"curl -s '{url}'"
    try:
        res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        output = res.stdout.strip()
        return {'action': 'result', 'output': output}
    except Exception as e:
        return {'action': 'error', 'message': str(e)}


@tool(
    name="duckduckgo_search",
    description="Perform a web search using duckduckgo-search package.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
            "max_results": {"type": "integer", "description": "Maximum number of results to return."},
            "region": {"type": "string", "description": "Region code (e.g., 'wt-wt')."},
            "safesearch": {"type": "string", "description": "Safe search level: 'Off', 'Moderate', or 'Strict'."}
        },
        "required": ["query"]
    },
    examples=[
        "duckduckgo_search({'query': 'python programming', 'max_results': 5})"
    ],
    usage="Use this to search the web via DuckDuckGo ."
)
def duckduckgo_search(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    """Perform a DuckDuckGo search using the `duckduckgo-search` package (DDGS).

    Uses the documented `DDGS` class and its `text()` method. Returns a simplified
    list of results with `title`, `href` (or `url`), and `body` (or `snippet`).
    """
    query = (args.get('query') or '').strip()
    if not query:
        return {'action': 'error', 'message': 'No query provided.'}

    try:
        max_results = int(args.get('max_results')) if args.get('max_results') is not None else None
    except Exception:
        max_results = None

    region = args.get('region', None)
    safesearch = args.get('safesearch', 'moderate')
    # Normalize common values to the library's expected lowercase strings
    if isinstance(safesearch, str):
        safesearch = safesearch.strip().lower()
        if safesearch in ('off', 'false'):
            safesearch = 'off'
        elif safesearch in ('on', 'true'):
            safesearch = 'on'
        else:
            safesearch = 'moderate'

    if not execute:
        return {'action': 'propose', 'proposal': f"duckduckgo: {query[:140]}"}

    # Try to use the modern DDGS class first, fall back to older `ddg` function if present
    try:
        import warnings as _warnings
        # Suppress any warnings during import/instantiation of DDGS (including rename notice)
        # Some versions emit a noisy RuntimeWarning during import/instantiation.
        # As a last-resort, temporarily monkeypatch warnings.warn to ensure silence.
        _orig_warn = _warnings.warn
        try:
            _warnings.warn = lambda *a, **k: None
            from duckduckgo_search import DDGS
            ddgs = DDGS()
        finally:
            _warnings.warn = _orig_warn
    except Exception:
        ddgs = None

    try:
        if ddgs is not None:
            results = ddgs.text(query, region=region, safesearch=safesearch, max_results=max_results)
        else:
            # Older API compatibility: try to import ddg function
            from duckduckgo_search import ddg as _ddg_func
            results = _ddg_func(query, region=region, safesearch=safesearch, max_results=max_results)

        if not results:
            results = []

        simplified = []
        limit = max_results if isinstance(max_results, int) else len(results)
        for r in (results or [])[:limit]:
            simplified.append({
                'title': r.get('title'),
                'href': r.get('href') or r.get('url') or r.get('link'),
                'body': r.get('body') or r.get('snippet') or r.get('text')
            })
        return {'action': 'result', 'output': simplified}

    except Exception as e:
        # Try to produce an actionable error message for common issues
        try:
            from duckduckgo_search import exceptions as ddg_ex
            if isinstance(e, getattr(ddg_ex, 'RatelimitException', Exception)):
                return {'action': 'error', 'message': 'DuckDuckGo rate limit exceeded (RatelimitException)'}
            if isinstance(e, getattr(ddg_ex, 'TimeoutException', Exception)):
                return {'action': 'error', 'message': 'DuckDuckGo request timed out (TimeoutException)'}
        except Exception:
            pass
        return {'action': 'error', 'message': f'duckduckgo-search error: {e}'}


@tool(
    name="puppeteer_run",
    description="Run simple Puppeteer actions for complex interactions with rendered webpages via Node.js (screenshot, extract text/html, evaluate script).",
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The URL to navigate to."},
            "action": {"type": "string", "description": "Action to perform: 'screenshot', 'text', 'html', or 'evaluate'."},
            "selector": {"type": "string", "description": "CSS selector used for 'text' or 'html' actions."},
            "path": {"type": "string", "description": "Filesystem path for saving screenshots (used with 'screenshot')."},
            "script": {"type": "string", "description": "JS function string to evaluate when action is 'evaluate' (e.g. '() => document.title')."},
            "headless": {"type": "boolean", "description": "Run browser in headless mode (default true)."},
            "viewport": {"type": "object", "description": "Viewport dict with 'width' and 'height'."},
            "timeout": {"type": "integer", "description": "Timeout in seconds for navigation (default 30)."}
        },
        "required": ["action"]
    },
    examples=[
        # Multi-line example text that is explicit for simpler LLMs to parse
        (
            "puppeteer_run({\n"
            "  'url': 'https://example.com',\n"
            "  'action': 'text',\n"
            "  'selector': 'h1'\n"
            "})\n\n"
            "Explanation: Navigate to https://example.com and extract innerText of the first <h1>.\n"
            "Keys: 'url' = webpage to open, 'action' = what to do ('text'|'html'|'screenshot'|'evaluate'),\n"
            "'selector' = CSS selector when extracting text or html. Provide 'path' when taking a screenshot.\n"
            "When 'execute' is False, the tool returns a proposed command summary. When 'execute' is True, Node.js and the npm package 'puppeteer' must be installed.\n"
        ),
        (
            "puppeteer_run({\n"
            "  'url': 'https://example.com',\n"
            "  'action': 'evaluate',\n"
            "  'script': \"() => document.title\"\n"
            "})\n\n"
            "Explanation: Run a small JS function inside the page and return the result. Use 'evaluate' for arbitrary DOM queries and transformations.\n"
        ),
        (
            "puppeteer_run({\n"
            "  'url': 'https://example.com',\n"
            "  'action': 'evaluate',\n"
            "  'script': \"() => Array.from(document.querySelectorAll('video')).map(v => ({src: v.currentSrc || v.src, sources: Array.from(v.querySelectorAll('source')).map(s => s.src), poster: v.poster}))\"\n"
            "})\n\n"
            "Explanation: Find all <video> elements and return their currentSrc, any nested <source> URLs, and poster images. Use this to locate explicit stream URLs embedded in the DOM.\n"
        ),
        (
            "puppeteer_run({\n"
            "  'url': 'https://example.com',\n"
            "  'action': 'evaluate',\n"
            "  'script': \"() => Array.from(document.querySelectorAll('img')).filter(i => i.src).map(i => ({src: i.src, alt: i.alt, width: i.naturalWidth, height: i.naturalHeight}))\"\n"
            "})\n\n"
            "Explanation: Return all images with their src and attributes. Modify the filter to locate images by substring, alt text, or size (e.g., thumbnails vs full-size images).\n"
        ),
        (
            "puppeteer_run({\n"
            "  'url': 'https://example.com',\n"
            "  'action': 'evaluate',\n"
            "  'script': \"() => { const v = document.querySelector('video'); if(!v) return null; const c = document.createElement('canvas'); c.width = v.videoWidth || 640; c.height = v.videoHeight || 360; c.getContext('2d').drawImage(v,0,0); return c.toDataURL('image/png'); }\"\n"
            "})\n\n"
            "Explanation: Capture a single frame from the first <video> element as a PNG data URL. Useful when the video uses blob URLs or MediaStreams where a direct URL is not available.\n"
        )
    ],
    usage=(
        "Use this tool to perform headless browser actions via Puppeteer. Steps:\n"
        "1) Call with execute=False to get a concise proposal (safe for planning).\n"
        "2) If approved, call again with execute=True to actually run the action.\n"
        "3) If Node.js or 'puppeteer' is absent, the tool returns a clear error message explaining how to install them (e.g., 'npm install puppeteer').\n"
        "4) For extracting video or image information: prefer 'evaluate' with a small JS function string. Examples above show exact script strings to:\n"
        "   - List <video> elements and their current sources and nested <source> URLs.\n"
        "   - List <img> elements with src and size attributes (use filter predicates to find specific images).\n"
        "   - Capture a single frame from a <video> as a data URL (works even for blob or MediaStream-based video).\n"
        "Notes: Some streams are not exposed as plain URLs (they may be blob: or MediaStream objects); in those cases capture a snapshot via a canvas (see examples) or inspect network requests separately if necessary.\n"
    )
)
def puppeteer_run(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    """Run Puppeteer via a small Node runner.

    This tool requires a Node.js runtime and the package 'puppeteer' installed in the environment
    (install with: `npm install puppeteer`). It communicates with a Node script `node_tools/puppeteer_runner.js`
    which reads a JSON payload from stdin and performs the requested action, returning JSON.

    Example workflows for a simple LLM:
    - Extract text: `puppeteer_run({'url':'https://example.com','action':'text','selector':'h1'})`
    - Screenshot: `puppeteer_run({'url':'https://example.com','action':'screenshot','path':'/tmp/s.png'})`
    - Evaluate title: `puppeteer_run({'url':'https://example.com','action':'evaluate','script':'() => document.title'})`
    - Find video sources: `puppeteer_run({'url':'https://example.com','action':'evaluate','script': "() => Array.from(document.querySelectorAll('video')).map(v => ({src: v.currentSrc || v.src, sources: Array.from(v.querySelectorAll('source')).map(s => s.src), poster: v.poster}))"})`
    - List images: `puppeteer_run({'url':'https://example.com','action':'evaluate','script': "() => Array.from(document.querySelectorAll('img')).filter(i => i.src).map(i => ({src: i.src, alt: i.alt, width: i.naturalWidth, height: i.naturalHeight}))"})`
    - Capture a video frame (data URL): `puppeteer_run({'url':'https://example.com','action':'evaluate','script': "() => { const v = document.querySelector('video'); if(!v) return null; const c = document.createElement('canvas'); c.width=v.videoWidth||640; c.height=v.videoHeight||360; c.getContext('2d').drawImage(v,0,0); return c.toDataURL('image/png'); }"})`

    The examples in the decorator give exact payload forms so simpler agents can construct correct calls.
    """
    action = (args.get('action') or '').strip().lower()
    if not action:
        return {'action': 'error', 'message': "No action provided. Use 'screenshot', 'text', 'html', or 'evaluate'."}

    # Build a short proposal for planning phases
    if not execute:
        proposal = f"puppeteer: action={action} url={args.get('url','(none)')} selector={args.get('selector','(none)')} headless={args.get('headless', True)}"
        return {'action': 'propose', 'proposal': proposal}

    # Execution path: verify Node.js present
    try:
        node_check = subprocess.run(['node', '--version'], capture_output=True, text=True)
        if node_check.returncode != 0:
            raise Exception('node not available')
    except Exception:
        return {'action': 'error', 'message': 'Node.js runtime not found. Install Node.js to use puppeteer (https://nodejs.org/).'}

    # Verify puppeteer is installed
    try:
        check = subprocess.run(['node', '-e', "require('puppeteer')"], capture_output=True, text=True)
        if check.returncode != 0:
            raise Exception('puppeteer not installed')
    except Exception:
        return {'action': 'error', 'message': "The npm package 'puppeteer' is not installed. Run 'npm install puppeteer' in the project root."}

    # Locate the runner script
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'node_tools', 'puppeteer_runner.js')
    if not os.path.exists(runner):
        return {'action': 'error', 'message': f'Puppeteer runner script not found at {runner}.'}

    payload = {
        'url': args.get('url'),
        'action': action,
        'selector': args.get('selector'),
        'path': args.get('path'),
        'script': args.get('script'),
        'headless': args.get('headless', True),
        'viewport': args.get('viewport'),
        'timeout': args.get('timeout', 30),
        'fullPage': args.get('fullPage', False),
        'executablePath': args.get('executablePath')
    }

    try:
        proc = subprocess.run(['node', runner], input=json.dumps(payload), capture_output=True, text=True, timeout=args.get('timeout', 60))
        stdout = (proc.stdout or '')
        stderr = (proc.stderr or '')

        # Attempt robust JSON extraction from stdout/stderr: handle prefixes, suffixes, or split JSON
        def _parse_json_from_text(text: str):
            if not text:
                return None
            # try direct parse
            try:
                return json.loads(text)
            except Exception:
                pass
            # try to find a JSON object substring
            first = text.find('{')
            last = text.rfind('}')
            if first != -1 and last != -1 and last > first:
                candidate = text[first:last+1]
                try:
                    return json.loads(candidate)
                except Exception:
                    pass
            return None

        res_json = _parse_json_from_text(stdout)
        if not res_json:
            res_json = _parse_json_from_text(stderr)
        if not res_json:
            # combine streams without inserting extra characters to allow seamless reassembly
            res_json = _parse_json_from_text(stdout + stderr)

        if res_json:
            if res_json.get('status') == 'ok':
                return {'action': 'result', 'output': res_json.get('output')}
            return {'action': 'error', 'message': res_json.get('message', 'Node runner reported an error'), 'diagnostic': res_json.get('diagnostic')}

        # If parsing failed, return helpful diagnostic excerpts
        short_stdout = (stdout[:1000] + '...') if len(stdout) > 1000 else stdout
        short_stderr = (stderr[:1000] + '...') if len(stderr) > 1000 else stderr
        return {
            'action': 'error',
            'message': 'Invalid response from Puppeteer runner (could not parse JSON).',
            'diagnostic': {
                'stdout_excerpt': short_stdout,
                'stderr_excerpt': short_stderr,
                'stdout_len': len(stdout),
                'stderr_len': len(stderr)
            }
        }

    except subprocess.TimeoutExpired as e:
        return {'action': 'error', 'message': f'Puppeteer runner timed out: {e}'}
    except Exception as e:
        return {'action': 'error', 'message': str(e)}


def load_secrets(context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Load secrets for tools.

    Priority:
    1. Use context['secrets'] if provided and is a dict.
    2. Use environment variables GEMINI_API_KEY or TERMINAL_BRAIN_GEMINI_KEY.
    3. Load secrets.json from package directory or current working directory.

    Returns a dict or None on failure.
    """
    # 1) context-provided secrets
    if context and isinstance(context.get('secrets'), dict):
        return context.get('secrets')

    # 2) environment variables
    env_key = os.environ.get('GEMINI_API_KEY') or os.environ.get('TERMINAL_BRAIN_GEMINI_KEY')
    if env_key:
        return {'gemini_api_key': env_key}

    # 3) repository secrets.json
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'secrets.json'),
        os.path.join(os.getcwd(), 'secrets.json')
    ]
    for path in candidates:
        try:
            if os.path.exists(path):
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception:
            # Ignore read errors here; caller will handle None
            pass
    return None


@tool(
    name="above_my_paygrade",
    description="Escalate a task to an external LLM (Google Gemini) for tough problems.",
    parameters={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "The prompt to send to the external LLM."
            },
            "diagnostic": {
                "type": "boolean",
                "description": "If true, perform a diagnostic check instead of generating content."
            }
        },
        "required": ["prompt"]
    },
    examples=[
        "above_my_paygrade({'prompt': 'Analyze this complex bug and propose a fix'})"
    ],
    usage="Use when the agent determines a task may be too complex — queries an external model using configured API key."
)
def above_my_paygrade(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    """Ask Google Gemini for help on complicated tasks.
    Targeting Free Tier models (e.g., Gemini 1.5 Flash).
    """
    import requests

    diagnostic = args.get('diagnostic', False)
    prompt = args.get('prompt', '')

    if not diagnostic and not prompt:
        return {'action': 'error', 'message': 'No prompt provided.'}

    if not execute:
        proposal = f"Query external model for advanced help: {prompt[:140]}"
        return {'action': 'propose', 'proposal': proposal}

    # Centralized secrets loading
    secrets = load_secrets(context)
    if not secrets:
        return {'action': 'error', 'message': 'Secrets file not found or unreadable.'}

    api_key = secrets.get('gemini_api_key') if isinstance(secrets, dict) else None
    if not api_key:
        return {'action': 'error', 'message': 'Gemini API key not configured in secrets.'}
    if DEBUG or (context and context.get('verbose')):
        print(f"[above_my_paygrade] Using Gemini API key: {'***' if api_key else 'MISSING'}")

    # Base URL for Gemini v1beta (Free tier friendly)
    base_url = 'https://generativelanguage.googleapis.com/v1beta'

    # 1. Diagnostic Mode or Model Selection
    # To ensure free-tier usage, we look for 'gemini-1.5-flash' which has generous free limits.
    target_model = "models/gemini-2.5-flash" 
    
    if diagnostic:
        try:
            models_url = f'{base_url}/models'
            if DEBUG or (context and context.get('verbose')):
                print(f"[above_my_paygrade] Diagnostic GET -> {models_url} params=key: {'***' if api_key else 'MISSING'}")
            resp = requests.get(models_url, params={'key': api_key}, timeout=15)
            if DEBUG or (context and context.get('verbose')):
                print(f"[above_my_paygrade] Diagnostic response: {resp.status_code} text_excerpt: {resp.text[:2000]}")
            return {'action': 'result', 'output': {'status_code': resp.status_code, 'text_excerpt': resp.text[:800]}}
        except Exception as e:
            if DEBUG:
                print(f"[above_my_paygrade] Diagnostic network error: {e}")
            return {'action': 'error', 'message': f'Diagnostic network error: {e}'}

    # 2. Generation Call logic
    url = f"{base_url}/{target_model}:generateContent"
    
    # Correct Gemini Payload format
    payload = {
        "contents": [{
            "parts": [{"text": prompt}]
        }],
        "generationConfig": {
            "temperature": 0.2
        }
    }

    if DEBUG or (context and context.get('verbose')):
        print(f"[above_my_paygrade] POST -> {url}")
        print(f"[above_my_paygrade] Payload (excerpt): {str(payload)[:2000]}")

    last_exc = None
    for attempt in range(1, 4):
        try:
            resp = requests.post(
                url, 
                params={'key': api_key}, 
                headers={'Content-Type': 'application/json'},
                json=payload, 
                timeout=30
            )

            if DEBUG or (context and context.get('verbose')):
                print(f"[above_my_paygrade] Response status: {resp.status_code}")
                # Show small excerpt of text (masked if large)
                print(f"[above_my_paygrade] Response text excerpt: {resp.text[:2000]}")
            
            if resp.status_code != 200:
                # Handle Rate Limits (Free Tier status 429)
                if resp.status_code == 429:
                    return {'action': 'error', 'message': 'Gemini Free Tier rate limit exceeded (429). Try again later.'}
                
                # Retry for 5xx errors
                if 500 <= resp.status_code < 600 and attempt < 3:
                    time.sleep(1 * (2 ** (attempt - 1)))
                    continue
                return {'action': 'error', 'message': f'Gemini error: {resp.status_code} {resp.text[:400]}'}
            
            # Parse Gemini response structure
            res_json = resp.json()
            try:
                # Extracting the text from the standard Gemini response candidate
                output_text = res_json['candidates'][0]['content']['parts'][0]['text']
                if DEBUG or (context and context.get('verbose')):
                    print(f"[above_my_paygrade] Extracted text excerpt: {output_text[:2000]}")
                return {'action': 'result', 'output': output_text}
            except (KeyError, IndexError):
                if DEBUG or (context and context.get('verbose')):
                    print(f"[above_my_paygrade] Unexpected response format, dumping json excerpt")
                    try:
                        import json as _json
                        print(_json.dumps(res_json)[:2000])
                    except Exception:
                        pass
                return {'action': 'error', 'message': 'Unexpected response format from Gemini', 'diagnostic': res_json}

        except Exception as e:
            last_exc = e
            if DEBUG or (context and context.get('verbose')):
                print(f"[above_my_paygrade] Network error attempt {attempt}: {e}")
            if attempt < 3:
                time.sleep(1 * (2 ** (attempt - 1)))
                continue
            return {'action': 'error', 'message': f'Network error after {attempt} attempts: {e}'}

    return {'action': 'error', 'message': f'Failed to reach Gemini: {last_exc}'}


@tool(
    name="read_file",
    description="Read the contents of a file.",
    parameters={
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "The absolute path to the file to read."
            },
            "start_line": {
                "type": "integer",
                "description": "The line number to start reading from (1-based). Optional."
            },
            "end_line": {
                "type": "integer",
                "description": "The line number to end reading at (1-based). Optional."
            }
        },
        "required": ["file_path"]
    },
    examples=[
        "read_file({'file_path': '/home/user/document.txt'})",
        "read_file({'file_path': '/home/user/script.py', 'start_line': 10, 'end_line': 20})"
    ],
    usage="Use this to read file contents. Specify line ranges for partial reading."
)
def read_file(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    file_path = args.get('file_path', '')
    start_line = args.get('start_line')
    end_line = args.get('end_line')
    
    if not file_path:
        return {'action': 'error', 'message': 'No file path provided.'}
    
    if not os.path.exists(file_path):
        return {'action': 'error', 'message': f'File does not exist: {file_path}'}
    
    if not execute:
        return {'action': 'propose', 'proposal': f'Read file: {file_path}'}
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            if start_line is not None and end_line is not None:
                lines = f.readlines()
                start_idx = max(0, start_line - 1)
                end_idx = min(len(lines), end_line)
                content = ''.join(lines[start_idx:end_idx])
            else:
                content = f.read()
        return {'action': 'result', 'output': content}
    except Exception as e:
        return {'action': 'error', 'message': f'Failed to read file: {e}'}


@tool(
    name="write_file",
    description="Write or overwrite a file with the given content.",
    parameters={
        "type": "object",
        "properties": {
            "file_path": {
                "type": "string",
                "description": "The absolute path to the file to write."
            },
            "content": {
                "type": "string",
                "description": "The content to write to the file."
            },
            "append": {
                "type": "boolean",
                "description": "If true, append to the file instead of overwriting. Default is false."
            }
        },
        "required": ["file_path", "content"]
    },
    examples=[
        "write_file({'file_path': '/home/user/newfile.txt', 'content': 'Hello World'})",
        "write_file({'file_path': '/home/user/log.txt', 'content': 'New entry', 'append': true})"
    ],
    usage="Use this to create or modify files. Be careful with existing files as they will be overwritten unless append is true."
)
def write_file(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    file_path = args.get('file_path', '')
    content = args.get('content', '')
    append = args.get('append', False)
    
    if not file_path:
        return {'action': 'error', 'message': 'No file path provided.'}
    
    if not execute:
        action = 'Append to' if append else 'Write to'
        return {'action': 'propose', 'proposal': f'{action} file: {file_path}'}
    
    try:
        mode = 'a' if append else 'w'
        with open(file_path, mode, encoding='utf-8') as f:
            f.write(content)
        return {'action': 'result', 'output': f'Successfully {"appended to" if append else "wrote to"} {file_path}'}
    except Exception as e:
        return {'action': 'error', 'message': f'Failed to write file: {e}'}


@tool(
    name="create_dir",
    description="Create a new directory.",
    parameters={
        "type": "object",
        "properties": {
            "dir_path": {
                "type": "string",
                "description": "The absolute path of the directory to create."
            },
            "parents": {
                "type": "boolean",
                "description": "If true, create parent directories as needed. Default is false."
            }
        },
        "required": ["dir_path"]
    },
    examples=[
        "create_dir({'dir_path': '/home/user/newdir'})",
        "create_dir({'dir_path': '/home/user/deep/nested/dir', 'parents': true})"
    ],
    usage="Use this to create directories. Use parents=true to create nested directory structures."
)
def create_dir(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    dir_path = args.get('dir_path', '')
    parents = args.get('parents', False)
    
    if not dir_path:
        return {'action': 'error', 'message': 'No directory path provided.'}
    
    if not execute:
        return {'action': 'propose', 'proposal': f'Create directory: {dir_path}'}
    
    try:
        if parents:
            os.makedirs(dir_path, exist_ok=True)
        else:
            os.mkdir(dir_path)
        return {'action': 'result', 'output': f'Successfully created directory: {dir_path}'}
    except FileExistsError:
        return {'action': 'error', 'message': f'Directory already exists: {dir_path}'}
    except Exception as e:
        return {'action': 'error', 'message': f'Failed to create directory: {e}'}


@tool(
    name="delete_file",
    description="Delete a file or empty directory.",
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "The absolute path to the file or directory to delete."
            },
            "recursive": {
                "type": "boolean",
                "description": "If true, recursively delete directories. Default is false."
            }
        },
        "required": ["path"]
    },
    examples=[
        "delete_file({'path': '/home/user/oldfile.txt'})",
        "delete_file({'path': '/home/user/olddir', 'recursive': true})"
    ],
    usage="Use this to delete files or directories. Be careful - deletions are permanent. Use recursive=true for directories with contents."
)
def delete_file(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    path = args.get('path', '')
    recursive = args.get('recursive', False)
    
    if not path:
        return {'action': 'error', 'message': 'No path provided.'}
    
    if not execute:
        return {'action': 'propose', 'proposal': f'Delete: {path}'}
    
    try:
        if not os.path.exists(path):
            return {'action': 'error', 'message': f'Path does not exist: {path}'}
        
        if os.path.isdir(path):
            if recursive:
                import shutil
                shutil.rmtree(path)
            else:
                # Check if directory is empty
                if os.listdir(path):
                    return {'action': 'error', 'message': f'Directory is not empty: {path}. Use recursive=true to delete.'}
                os.rmdir(path)
        else:
            os.remove(path)
        
        return {'action': 'result', 'output': f'Successfully deleted: {path}'}
    except Exception as e:
        return {'action': 'error', 'message': f'Failed to delete: {e}'}


@tool(
    name="move_file",
    description="Move or rename a file or directory.",
    parameters={
        "type": "object",
        "properties": {
            "source_path": {
                "type": "string",
                "description": "The absolute path to the source file or directory."
            },
            "dest_path": {
                "type": "string",
                "description": "The absolute path to the destination."
            }
        },
        "required": ["source_path", "dest_path"]
    },
    examples=[
        "move_file({'source_path': '/home/user/oldname.txt', 'dest_path': '/home/user/newname.txt'})",
        "move_file({'source_path': '/home/user/file.txt', 'dest_path': '/tmp/file.txt'})"
    ],
    usage="Use this to move files/directories to new locations or rename them."
)
def move_file(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    source_path = args.get('source_path', '')
    dest_path = args.get('dest_path', '')
    
    if not source_path or not dest_path:
        return {'action': 'error', 'message': 'Both source_path and dest_path are required.'}
    
    if not execute:
        return {'action': 'propose', 'proposal': f'Move {source_path} to {dest_path}'}
    
    try:
        if not os.path.exists(source_path):
            return {'action': 'error', 'message': f'Source does not exist: {source_path}'}
        
        os.rename(source_path, dest_path)
        return {'action': 'result', 'output': f'Successfully moved {source_path} to {dest_path}'}
    except Exception as e:
        return {'action': 'error', 'message': f'Failed to move: {e}'}


# Voice control tools
@tool(
    name="voice_speak",
    description="Speak text aloud using text-to-speech.",
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The text to speak aloud."
            }
        },
        "required": ["text"]
    },
    examples=[
        "voice_speak({'text': 'Hello, how can I help you today?'})",
        "voice_speak({'text': 'The task has been completed successfully.'})"
    ],
    usage="Use this to speak responses to the user using TTS."
)
def voice_speak(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    text = args.get('text', '')
    if not text:
        return {'action': 'error', 'message': 'No text provided.'}
    
    if not execute:
        return {'action': 'propose', 'proposal': f'Speak: {text[:100]}...'}
    
    try:
        from voice import speak
        speak(text, blocking=False)
        return {'action': 'result', 'output': f'Speaking: {text}'}
    except ImportError:
        return {'action': 'error', 'message': 'Voice control module not available.'}
    except Exception as e:
        return {'action': 'error', 'message': f'TTS error: {e}'}


@tool(
    name="voice_listen",
    description="Listen for voice input and transcribe it to text.",
    parameters={
        "type": "object",
        "properties": {},
        "required": []
    },
    examples=[
        "voice_listen({})"
    ],
    usage="Use this to get voice input from the user when they prefer speaking."
)
def voice_listen(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    if not execute:
        return {'action': 'propose', 'proposal': 'Listen for voice input'}
    
    try:
        from voice import listen
        text = listen()
        if text:
            return {'action': 'result', 'output': f'User said: {text}'}
        else:
            return {'action': 'result', 'output': 'No speech detected.'}
    except ImportError:
        return {'action': 'error', 'message': 'Voice control module not available.'}
    except Exception as e:
        return {'action': 'error', 'message': f'STT error: {e}'}


@tool(
    name="voice_toggle",
    description="Toggle voice control features (TTS, STT, clipboard mode).",
    parameters={
        "type": "object",
        "properties": {
            "feature": {
                "type": "string",
                "description": "Feature to toggle: 'tts', 'stt', or 'clipboard'."
            },
            "enabled": {
                "type": "boolean",
                "description": "Set to true to enable, false to disable. Omit to toggle."
            }
        },
        "required": ["feature"]
    },
    examples=[
        "voice_toggle({'feature': 'tts', 'enabled': true})",
        "voice_toggle({'feature': 'stt', 'enabled': false})",
        "voice_toggle({'feature': 'clipboard'})"
    ],
    usage="Use this to control voice features like TTS, STT, and clipboard typing mode."
)
def voice_toggle(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    feature = args.get('feature', '').lower()
    enabled = args.get('enabled')  # None means toggle
    
    if feature not in ['tts', 'stt', 'clipboard']:
        return {'action': 'error', 'message': "Feature must be 'tts', 'stt', or 'clipboard'."}
    
    if not execute:
        action = 'toggle' if enabled is None else ('enable' if enabled else 'disable')
        return {'action': 'propose', 'proposal': f'{action.capitalize()} {feature.upper()}'}
    
    try:
        from voice import toggle_stt, toggle_tts, toggle_clipboard_mode
        
        if feature == 'tts':
            toggle_tts(enabled)
        elif feature == 'stt':
            toggle_stt(enabled)
        elif feature == 'clipboard':
            toggle_clipboard_mode(enabled)
        
        return {'action': 'result', 'output': f'{feature.upper()} toggled successfully.'}
    except ImportError:
        return {'action': 'error', 'message': 'Voice control module not available.'}
    except Exception as e:
        return {'action': 'error', 'message': f'Toggle error: {e}'}


@tool(
    name="clipboard_copy",
    description="Copy text to the system clipboard.",
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The text to copy to clipboard."
            }
        },
        "required": ["text"]
    },
    examples=[
        "clipboard_copy({'text': 'Hello World'})",
        "clipboard_copy({'text': 'some code to copy'})"
    ],
    usage="Use this to copy text to the system clipboard for pasting elsewhere."
)
def clipboard_copy(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    text = args.get('text', '')
    if not text:
        return {'action': 'error', 'message': 'No text provided.'}
    
    if not execute:
        return {'action': 'propose', 'proposal': f'Copy to clipboard: {text[:50]}...'}
    
    try:
        from voice import ClipboardManager
        clipboard = ClipboardManager()
        if clipboard.copy(text):
            return {'action': 'result', 'output': 'Text copied to clipboard.'}
        else:
            return {'action': 'error', 'message': 'Failed to copy to clipboard.'}
    except ImportError:
        # Fallback to subprocess
        try:
            proc = subprocess.Popen(['xclip', '-selection', 'clipboard'], stdin=subprocess.PIPE)
            proc.communicate(input=text.encode('utf-8'))
            if proc.returncode == 0:
                return {'action': 'result', 'output': 'Text copied to clipboard.'}
            return {'action': 'error', 'message': 'xclip failed.'}
        except Exception as e:
            return {'action': 'error', 'message': f'Clipboard error: {e}'}
    except Exception as e:
        return {'action': 'error', 'message': f'Clipboard error: {e}'}


@tool(
    name="clipboard_type",
    description="Type text at the current cursor position in any application using clipboard paste.",
    parameters={
        "type": "object",
        "properties": {
            "text": {
                "type": "string",
                "description": "The text to type at cursor position."
            }
        },
        "required": ["text"]
    },
    examples=[
        "clipboard_type({'text': 'Hello World'})",
        "clipboard_type({'text': 'This will be typed where the cursor is.'})"
    ],
    usage="Use this to type text anywhere in the desktop environment."
)
def clipboard_type(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    text = args.get('text', '')
    if not text:
        return {'action': 'error', 'message': 'No text provided.'}
    
    if not execute:
        return {'action': 'propose', 'proposal': f'Type at cursor: {text[:50]}...'}
    
    try:
        from voice import ClipboardManager
        clipboard = ClipboardManager()
        if clipboard.type_text(text):
            return {'action': 'result', 'output': 'Text typed at cursor position.'}
        else:
            return {'action': 'error', 'message': 'Failed to type text.'}
    except ImportError:
        # Fallback to subprocess
        try:
            proc = subprocess.Popen(['xclip', '-selection', 'clipboard'], stdin=subprocess.PIPE)
            proc.communicate(input=text.encode('utf-8'))
            if proc.returncode == 0:
                subprocess.run(['xdotool', 'key', 'ctrl+v'], check=True)
                return {'action': 'result', 'output': 'Text typed at cursor position.'}
            return {'action': 'error', 'message': 'Failed to type text.'}
        except Exception as e:
            return {'action': 'error', 'message': f'Type error: {e}'}