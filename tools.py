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
        subprocess.run(["tmux", "send-keys", "-t", tmux_target, cmd, "Enter"])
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