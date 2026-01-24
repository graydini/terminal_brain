"""Decorator-based tool system.
Each tool is defined with a decorator that includes its schema and metadata.
"""

import subprocess
import shlex
import time
import inspect
from typing import Dict, Any, Callable, Optional
import functools

# Global registry for tools
TOOL_REGISTRY = {}


def tool(name: str, description: str, examples: list = None, usage: str = ""):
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
    """Request additional tools by returning selected tool names using context['select_tools'] callback."""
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
