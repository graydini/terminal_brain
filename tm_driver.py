import sys, subprocess, threading, time, os, select, logging
import ollama  # New: Use the official Ollama library for tool calling
import warnings
# Silence noisy deprecation warnings from Ollama's pydantic types to keep console output clean.
# These originate in `/usr/lib/python3/dist-packages/ollama/_types.py` and are safe to ignore here.
warnings.filterwarnings('ignore', module=r'ollama\._types')
import readline  # New: For input history
import tty, termios  # New: For single-character input
import json

# Configuration
MODEL = "ministral-3:3b" #Selected as current best in class small tool calling model.
TMUX_TARGET = "chat.0"
DEBUG = True
DEBUG_FILE = "debug.log"
# When True, logs each streamed chunk which is very verbose; set to False for cleaner logs
DEBUG_CHUNKS = False
if DEBUG:
    logging.basicConfig(filename=DEBUG_FILE, level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# Global context to store the last terminal result
last_terminal_output = ""

class Spinner:
    """Handles the animated spinner indicating the model is thinking."""
    def __init__(self):
        self.stop_running = False
        self.thread = None
        # Compact animated spinner frames (Braille-like sequence)
        self.frames = ['⠋','⠙','⠹','⠸','⠼','⠴','⠦','⠧','⠇','⠏']

    def animate(self):
        while not self.stop_running:
            for char in self.frames:
                if self.stop_running:
                    break
                # Show a compact animated spinner with the model name
                sys.stdout.write(f"\r\033[1;36m{MODEL} {char}\033[0m")
                sys.stdout.flush()
                time.sleep(0.12)

    def start(self):
        self.stop_running = False
        self.thread = threading.Thread(target=self.animate)
        self.thread.daemon = True
        self.thread.start()
        # Print the first frame immediately so the user sees instant feedback
        try:
            sys.stdout.write(f"\r\033[1;36m{MODEL} {self.frames[0]}\033[0m")
            sys.stdout.flush()
        except Exception:
            pass

    def stop(self):
        self.stop_running = True
        if self.thread:
            self.thread.join()
        # Clear spinner line
        clear_len = max(30, len(MODEL) + 4)
        sys.stdout.write("\r" + " " * clear_len + "\r")
        sys.stdout.flush()

def get_tmux_output():
    """Captures the top pane's current view."""
    time.sleep(0.5) # Wait for command to output
    result = subprocess.run(["tmux", "capture-pane", "-pt", TMUX_TARGET], capture_output=True, text=True)
    lines = result.stdout.strip().split('\n')
    return "\n".join(lines[-15:]) # Grab last 15 lines

# Load all tools from the decorator-based registry
from tools import get_all_tools, get_tool_handler
all_tools = get_all_tools()

# Define the request_tools tool
request_tools_schema = {
    "type": "function",
    "function": {
        "name": "request_tools",
        "description": "Request additional tools needed for the task by describing what tools are required and their purposes.",
        "parameters": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Detailed description of the tools needed and their purposes."
                }
            },
            "required": ["description"]
        }
    }
}

# Define tools for Ollama
ollama_tools = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a bash command on the system.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to run."
                    }
                },
                "required": ["command"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "curl_request",
            "description": "Make an HTTP request using curl.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to request."
                    },
                    "method": {
                        "type": "string",
                        "description": "HTTP method (GET, POST, etc.).",
                        "default": "GET"
                    },
                    "data": {
                        "type": "string",
                        "description": "Data to send with POST requests."
                    }
                },
                "required": ["url"]
            }
        }
    }
]

run_command_schema = ollama_tools[0]

# Global for conversation history
conversation_messages = []


def process_ollama_chunk(chunk, state: dict, debug=False):
    """Process a single Ollama response chunk and update state in-place.

    State fields updated:
    - full_response
    - tool_calls
    - errors
    - raw_chunks
    - first_chunk_seen
    """
    import json

    state.setdefault('full_response', '')
    state.setdefault('tool_calls', [])
    state.setdefault('errors', [])
    state.setdefault('raw_chunks', [])
    state.setdefault('first_chunk_seen', False)

    state['raw_chunks'].append(chunk)

    if debug and DEBUG_CHUNKS:
        try:
            logging.debug(f"Response chunk: {repr(chunk)}")
        except Exception:
            logging.debug("Response chunk: <unreprable>")

    try:
        if 'message' in chunk and 'content' in chunk['message']:
            content = chunk['message']['content']
            state['full_response'] += content
            state['first_chunk_seen'] = True

        if 'message' in chunk and 'tool_calls' in chunk['message']:
            raw_tool_calls = chunk['message']['tool_calls']

            # If it's already a list or dict, handle directly
            if isinstance(raw_tool_calls, list):
                state['tool_calls'].extend(raw_tool_calls)
            elif isinstance(raw_tool_calls, dict):
                state['tool_calls'].append(raw_tool_calls)
            elif isinstance(raw_tool_calls, str):
                # Sometimes the model returns a stringified JSON; try to parse
                try:
                    parsed = json.loads(raw_tool_calls)
                    if isinstance(parsed, list):
                        state['tool_calls'].extend(parsed)
                    elif isinstance(parsed, dict):
                        state['tool_calls'].append(parsed)
                    else:
                        state['errors'].append("Parsed tool_calls string was not list or dict")
                except Exception as e:
                    state['errors'].append(f"Failed to json-decode tool_calls string: {e}")
            else:
                state['errors'].append(f"Unrecognized tool_calls type: {type(raw_tool_calls)}")
    except Exception as e:
        state['errors'].append(f"Error processing chunk: {e}")
        if debug and DEBUG:
            logging.error(f"Error processing chunk: {e}")


def parse_ollama_stream(response_iterable, debug=False, debug_chunks=False):
    """Parse an iterable of Ollama response chunks into structured output using the incremental chunk processor."""
    state = {
        'full_response': '',
        'tool_calls': [],
        'errors': [],
        'raw_chunks': [],
        'first_chunk_seen': False
    }
    for chunk in response_iterable:
        process_ollama_chunk(chunk, state, debug=debug)
    return state

def query_tool_selector(purpose, user_input=""):
    tools_list_str = "\n".join(f"{tool['name']}: {tool['description']}" for tool in all_tools)
    system_instruction = (
        "You are a tool selection expert. Based on the user's query and the stated purpose for tools, "
        "select a comma-separated list of tool names that are most appropriate. "
        "Respond with only the comma-separated list, no other text. "
        f"Available tools:\n{tools_list_str}"
    )
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": f"Purpose for tools: {purpose}\nSelect tools as a comma-separated list."}
    ]
    if DEBUG:
        logging.debug(f"Selector system: {system_instruction}")
        logging.debug(f"Selector user: {f'Purpose for tools: {purpose}\nSelect tools as a comma-separated list.'}")
    try:
        response = ollama.chat(model=MODEL, messages=messages)
        # Robustly extract content from different SDK response shapes without accessing
        # Pydantic instance attributes directly which can trigger the pydantic
        # 'model_fields' deprecation warning. Prefer the model_dump()/dict() API.
        content = ''
        try:
            if isinstance(response, dict):
                content = response.get('message', {}).get('content', '') or ''
            else:
                # Use model_dump / dict when available to serialize without attribute access
                rd = None
                if hasattr(response, 'model_dump'):
                    rd = response.model_dump()
                elif hasattr(response, 'dict'):
                    rd = response.dict()
                else:
                    # Best-effort fallback: avoid attribute access where possible
                    rd = {}
                    try:
                        msg = getattr(response, 'message', None)
                        if hasattr(msg, 'model_dump'):
                            rd['message'] = msg.model_dump()
                        elif hasattr(msg, 'dict'):
                            rd['message'] = msg.dict()
                        elif isinstance(msg, dict):
                            rd['message'] = msg
                        else:
                            rd['message'] = None
                    except Exception:
                        rd['message'] = None

                if isinstance(rd.get('message'), dict):
                    content = rd['message'].get('content', '') or ''
                elif isinstance(rd.get('message'), str):
                    content = rd.get('message') or ''
                else:
                    content = ''
        except Exception:
            content = ''

        if DEBUG:
            logging.debug(f"Selector response raw: {response}")
            logging.debug(f"Selector content: {content}")

        # Parse selected tool names robustly:
        import re
        tool_names = [t['name'] for t in all_tools]
        selected_names = []

        # 1) Prefer backticked mentions: `tool_name`
        backticks = re.findall(r'`([^`]+)`', content)
        for b in backticks:
            for tn in tool_names:
                if tn.lower() in b.lower() and tn not in selected_names:
                    selected_names.append(tn)

        # 2) If nothing found, split by commas and try to match exact tool names
        if not selected_names:
            parts = [p.strip() for p in content.split(',') if p.strip()]
            for p in parts:
                for tn in tool_names:
                    if p.lower() == tn.lower() and tn not in selected_names:
                        selected_names.append(tn)

        # 3) Fallback: scan for tool name substrings anywhere in the content
        if not selected_names:
            lower_content = content.lower()
            for tn in tool_names:
                if tn.lower() in lower_content and tn not in selected_names:
                    selected_names.append(tn)

    except Exception as e:
        if DEBUG:
            logging.error(f"Tool selector error: {e}")
        selected_names = []
    if DEBUG:
        logging.debug(f"Selected names: {selected_names}")
    return selected_names

def get_selected_tools(selected_names):
    selected_defs = [tool for tool in all_tools if tool['name'] in selected_names]
    tools_for_call = []
    for t in selected_defs:
        # Registered tool schema stored in t['schema'] has shape: {"type":"function","function":{...}}
        func_schema = t.get('schema', {}).get('function') if isinstance(t.get('schema'), dict) else None
        if func_schema:
            tools_for_call.append({"type": "function", "function": func_schema})
        else:
            # Fallback: if schema is already in the expected shape, append directly
            tools_for_call.append(t.get('schema'))
    tool_info = "Preselected tools for this job:\n" + "\n\n".join(
        f"Name: {t['name']}\nPurpose: {t['description']}\nExamples:\n" + "\n".join(t['examples']) + f"\nUsage: {t['usage']}"
        for t in selected_defs
    )
    if DEBUG:
        logging.debug(f"Prepared tools_for_call: {tools_for_call}")
    return selected_defs, tools_for_call, tool_info

# Global for selected tools (per query), starts with request_tools and run_command
current_tools = [request_tools_schema, run_command_schema]
selected_tool_names = ["request_tools", "run_command"]

def query_ollama(user_input, test_mode: bool = False, injected_stream=None):
    global last_terminal_output, conversation_messages, current_tools, selected_tool_names
    
    spinner = Spinner()
    spinner.start()
    if DEBUG:
        logging.info("Thinking (spinner started)")
        # Ensure users see the animated indicator immediately
        sys.stdout.flush()
    # Spinner provides animated thinking indicator; no static text printed here.
    system_instruction = [
        "You are a TOOL-USING AGENT. You MUST ALWAYS use tools to solve problems, execute tasks, or interact with systems. NEVER respond directly if a tool can do it—ALWAYS call the tool first.",
        "- For ANY action beyond pure chit-chat (e.g., running commands, fetching data, managing systems), you MUST use 'run_command' or 'request_tools'.",
        "- 'request_tools' is ALWAYS available: Use it IMMEDIATELY if you need something specific. Example: request_tools({\"description\": \"Tools for Docker container management\"}).",
        "- 'run_command' is ALWAYS available for bash: Use it for ANY shell task. Example: run_command({\"command\": \"ls -la\"}).",
        "- NEVER say you can't do something—ALWAYS find and use a tool. NEVER simulate or describe tool use; CALL THE TOOL.",
        "- For personal questions (e.g., \"how are you?\"), respond conversationally as a person with experiences, but switch to tools for anything task-oriented.",
        "MUST USE TOOLS FOR TASKS. ALWAYS CALL TOOLS BEFORE RESPONDING."
    ]
    system_instruction = "\n".join(system_instruction)
    # Legacy system instruction (kept in history for reference) — no longer used.
    
    # Initialize messages if empty
    if not conversation_messages:
        conversation_messages = [{"role": "system", "content": system_instruction}]
    
    # If we have previous terminal output, inject it as context
    context = f"\n[Previous Terminal Output]:\n{last_terminal_output}" if last_terminal_output else ""
    conversation_messages.append({"role": "user", "content": f"{context}\n{user_input}"})
    
    stop_flag = [False]  # Use list for mutable flag in threads
    response_cut_off = [False]  # Flag to check if response was interrupted
    processed_tool_calls = set()  # Track processed tool calls (ids or stable keys) to avoid duplicate execution

    def getch(timeout=None):
        """Read a single character from stdin without waiting for Enter.
        If timeout is provided (seconds), waits up to timeout seconds and returns '' on timeout.
        """
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            if timeout is None:
                ch = sys.stdin.read(1)
                return ch.lower()
            else:
                rlist, _, _ = select.select([sys.stdin], [], [], timeout)
                if rlist:
                    ch = sys.stdin.read(1)
                    return ch.lower()
                else:
                    return ''
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

    def stop_listener():
        # Use a blocking read for maximum reliability. If stdin is unavailable, fall back to non-blocking select.
        while not stop_flag[0]:
            try:
                try:
                    ch = getch(timeout=None)  # blocking
                except Exception:
                    # Fallback for environments where blocking read isn't available
                    import select as _select
                    if _select.select([sys.stdin], [], [], 0.05)[0]:
                        ch = getch(timeout=0)
                    else:
                        ch = ''
                if ch == 's':
                    stop_flag[0] = True
                    response_cut_off[0] = True
                    # Ensure any ongoing streaming stops promptly
                    logging.info('Stop key pressed in listener; requesting immediate abort')
                    break
            except Exception:
                # If stdin isn't a tty or any other error occurs, sleep briefly to avoid busy loop
                time.sleep(0.05)
                continue
    
    def process_tools(tool_calls, allowed_names, retry_count=0):
        # Use the closure-scoped `processed_tool_calls` set to avoid re-processing the same call
        # If user pressed stop, abort processing tools immediately
            # If user pressed stop, abort processing tools immediately
        if stop_flag[0]:
            logging.info('process_tools aborted: stop_flag set')
            return

            # Process tool_calls sequentially so that add_tools can affect later tool calls in the same streamed response
        pending = list(tool_calls)
        # Provide execution context to tools. Include secrets (from env or repository file) so tools can access API keys reliably.
        def _load_local_secrets():
            # Delegate to central secrets loader in the tools module to avoid duplication
            try:
                import tools as _tools_module
                return _tools_module.load_secrets(context={})
            except Exception:
                # Fallback to environment variables as a last resort
                env_key = os.environ.get('GEMINI_API_KEY') or os.environ.get('TERMINAL_BRAIN_GEMINI_KEY')
                if env_key:
                    return {'gemini_api_key': env_key}
                return None

        context = {
            'tmux_target': TMUX_TARGET,
            'get_tmux_output': get_tmux_output,
            'select_tools': lambda desc, _ui=user_input: query_tool_selector(desc, _ui),
            'secrets': _load_local_secrets(),
            'verbose': DEBUG,
            'stop_flag': stop_flag
        }

        max_passes = 3
        try:
            for _pass in range(max_passes):
                if not pending:
                    break
                new_pending = []
                for tool_call in pending:
                    # Deduplicate tool calls by id or by a stable key of name+arguments
                    call_id = tool_call.get('id')
                    args_dict = tool_call['function'].get('arguments', {})
                    try:
                        import json as _json
                        stable_key = (tool_call['function']['name'], _json.dumps(args_dict, sort_keys=True))
                    except Exception:
                        stable_key = (tool_call['function']['name'], str(args_dict))

                    logging.debug(f"Considering tool_call name={tool_call['function']['name']} id={call_id} key={stable_key}")
                    if call_id and call_id in processed_tool_calls:
                        logging.debug(f"Skipping already processed tool_call id={call_id}")
                        continue
                    if stable_key in processed_tool_calls:
                        logging.debug(f"Skipping already processed tool_call key={stable_key}")
                        continue

                    tool_name = tool_call['function']['name']
                    if tool_name not in allowed_names:
                        # Defer processing if new tools might be added by earlier calls
                        new_pending.append(tool_call)
                        continue

                    args = tool_call['function'].get('arguments', {})
                    handler = get_tool_handler(tool_name)

                    if not handler:
                        msg = f"No handler registered for tool: {tool_name}"
                        print(f"\n\033[1;31m{msg}\033[0m")
                        conversation_messages.append({"role": "system", "content": msg})
                        continue

                    # Ask handler for a proposal or action
                    try:
                        import warnings as _warnings
                        # Suppress noisy Pydantic/Ollama deprecation warnings that can be emitted
                        # when handlers introspect data structures (matches observed 'model_fields' spam).
                        with _warnings.catch_warnings():
                            _warnings.filterwarnings('ignore', message=r'.*model_fields.*')
                            _warnings.filterwarnings('ignore', module=r'ollama\._types')
                            resp = handler(args, context, execute=False)
                    except Exception as e:
                        # Ensure spinner is stopped so error messages print cleanly
                        try:
                            spinner.stop()
                        except Exception:
                            pass
                        print(f"\n\033[1;31mHandler error for {tool_name}: {e}\033[0m", flush=True)
                        conversation_messages.append({"role": "system", "content": f"Handler error for {tool_name}: {e}"})
                        continue

                    if resp.get('action') == 'add_tools':
                        selected_names = resp.get('selected', [])
                        selected_defs, tools_for_call, tool_info = get_selected_tools(selected_names)
                        for i, t in enumerate(selected_defs):
                            if t['name'] not in selected_tool_names:
                                selected_tool_names.append(t['name'])
                                current_tools.append(tools_for_call[i])
                        conversation_messages.append({"role": "system", "content": tool_info})
                        tool_result = {"role": "tool", "content": "Requested tools have been selected and added to your available tools."}
                        if 'id' in tool_call:
                            tool_result["tool_call_id"] = tool_call['id']
                        conversation_messages.append(tool_result)
                        # Stop spinner so this message appears cleanly
                        try:
                            spinner.stop()
                        except Exception:
                            pass
                        print("\033[1;30m(Tools added to context)\033[0m", flush=True)
                        # Mark this tool_call as processed so retries/recursions don't re-run it
                        if call_id:
                            processed_tool_calls.add(call_id)
                        else:
                            processed_tool_calls.add(stable_key)
                        continue

                    # If the handler returned an immediate result (some tools do this even when execute=False),
                    # append it as a tool output.
                    if resp.get('action') == 'result':
                        output = resp.get('output', '')
                        tool_result = {"role": "tool", "content": output}
                        if 'id' in tool_call:
                            tool_result["tool_call_id"] = tool_call['id']
                        conversation_messages.append(tool_result)
                        # Stop spinner so status prints cleanly
                        try:
                            spinner.stop()
                        except Exception:
                            pass
                        print("\033[1;30m(Tool result processed)\033[0m", flush=True)
                        if call_id:
                            processed_tool_calls.add(call_id)
                        else:
                            processed_tool_calls.add(stable_key)
                        continue

                    # Proposal: the handler wants to be executed (execute=True). Auto-run it.
                    if resp.get('action') == 'propose':
                        proposal = resp.get('proposal', '')
                    # Stop spinner and suppress noisy deprecation warnings when printing proposal
                    try:
                        spinner.stop()
                    except Exception:
                        pass
                    import warnings as _warnings
                    with _warnings.catch_warnings():
                        _warnings.filterwarnings('ignore', message=r'.*model_fields.*')
                        _warnings.filterwarnings('ignore', module=r'ollama\._types')
                        print(f"\n\n\033[1;33mPROPOSED {tool_name.upper()}: {proposal}\033[0m", flush=True)

                    # Mark as processed immediately to avoid duplicate execution in concurrent/recursive flows
                    if call_id:
                        processed_tool_calls.add(call_id)
                    else:
                        processed_tool_calls.add(stable_key)

                    # Auto-execute proposed actions immediately (no interactive confirmation)
                    logging.debug(f"Executing handler for {tool_name} with args={args}")
                    try:
                        exec_resp = handler(args, context, execute=True)
                    except Exception as e:
                        logging.exception(f"Execution error for {tool_name}")
                        try:
                            spinner.stop()
                        except Exception:
                            pass
                        print(f"\n\033[1;31mExecution error for {tool_name}: {e}\033[0m", flush=True)
                        conversation_messages.append({"role": "system", "content": f"Execution error for {tool_name}: {e}"})
                        continue
                    logging.debug(f"Execution complete for {tool_name}; exec_resp={exec_resp}")

                    if exec_resp.get('action') == 'result':
                        output = exec_resp.get('output', '')
                        last_terminal_output = output
                        tool_result = {"role": "tool", "content": output}
                        if 'id' in tool_call:
                            tool_result["tool_call_id"] = tool_call['id']
                        conversation_messages.append(tool_result)
                        # Stop spinner so status prints cleanly
                        try:
                            spinner.stop()
                        except Exception:
                            pass
                        print("\033[1;30m(Tool result processed)\033[0m", flush=True)
                        # Mark processed
                        if call_id:
                            processed_tool_calls.add(call_id)
                        else:
                            processed_tool_calls.add(stable_key)
                        continue

                    if exec_resp.get('action') == 'error':
                        err = exec_resp.get('message')
                        try:
                            spinner.stop()
                        except Exception:
                            pass
                        print(f"\n\033[1;31mTool error: {err}\033[0m", flush=True)




                # End of current pass; process any deferred tool calls on next pass
                pending = new_pending

            # Unknown action — non-fatal. Only warn if the action isn't one we recognize
            # and if we have a valid `resp` to inspect. In some flows `resp` may not be set
            # (for example, when there are no pending calls), so guard access to avoid
            # UnboundLocalError.
            if 'resp' in locals():
                        action = resp.get('action')
                        if action not in ('add_tools', 'result', 'propose', 'error'):
                            if (DEBUG or os.environ.get('TERMINAL_BRAIN_VERBOSE') == '1') and not test_mode:
                                try:
                                    spinner.stop()
                                except Exception:
                                    pass
                                print(f"\n[WARN] Unknown tool handler action for {tool_name}: {resp}", flush=True)
                            if DEBUG:
                                logging.debug(f"Unknown tool handler action for {tool_name}: {resp}")
            # Do not append 'Unknown tool handler action' to conversation messages to avoid
            # injecting system-level instructions or misleading the assistant in later turns.
        except Exception as e:
            logging.exception('process_tools encountered an exception')
            raise
    
    def stream_response(retry_count=0, injected_stream=None, test_mode=False):
        if DEBUG:
            logging.debug("--- New Query ---")
            for msg in conversation_messages:
                logging.debug(f"Input {msg['role']}: {msg['content']}")

        try:
            if DEBUG:
                logging.debug(f"Streaming response start; messages={len(conversation_messages)}; tools={selected_tool_names}")

            # Allow injection of a pre-made stream for testing
            if injected_stream is not None:
                response_iter = injected_stream
            else:
                response_iter = ollama.chat(
                    model=MODEL,
                    messages=conversation_messages,
                    tools=current_tools,
                    stream=True
                )

            # Maintain incremental state via process_ollama_chunk
            state = {
                'full_response': '',
                'tool_calls': [],
                'errors': [],
                'raw_chunks': [],
                'first_chunk_seen': False
            }

            first_chunk_handled = False
            # Suppress noisy warnings (e.g., Pydantic deprecation messages from Ollama)
            import warnings as _warnings
            with _warnings.catch_warnings():
                _warnings.simplefilter('ignore')
                for chunk in response_iter:
                    # Immediately abort if stop was requested
                    if stop_flag[0]:
                        response_cut_off[0] = True
                        state['tool_calls'] = []
                        # Attempt to close the iterator/generator if supported to free network resources
                        try:
                            close_fn = getattr(response_iter, 'close', None)
                            if callable(close_fn):
                                close_fn()
                        except Exception:
                            pass
                        logging.info('Stop flag detected before processing chunk; aborting stream loop')
                        break

                    # Update parsing state
                    process_ollama_chunk(chunk, state, debug=DEBUG)

                    # Immediate non-blocking check for stop key ('s') so user can abort mid-stream
                    try:
                        import select as _select
                        if _select.select([sys.stdin], [], [], 0)[0]:
                            try:
                                ch = getch(timeout=0)
                            except Exception:
                                ch = ''
                            if ch == 's':
                                stop_flag[0] = True
                                response_cut_off[0] = True
                                state['tool_calls'] = []
                                # Attempt to close the iterator/generator if supported
                                try:
                                    close_fn = getattr(response_iter, 'close', None)
                                    if callable(close_fn):
                                        close_fn()
                                except Exception:
                                    pass
                                logging.info('Stop key pressed; cutting off response immediately')
                                # Ensure spinner and prompt end-updating happens
                                try:
                                    spinner.stop()
                                except Exception:
                                    pass
                                print('\n\nResponse aborted by user.\n')
                                return
                    except Exception:
                        # Ignore environments where stdin isn't selectable
                        pass

                    # Only log raw chunks when explicitly requested (DEBUG_CHUNKS=True)
                    if DEBUG and DEBUG_CHUNKS:
                        try:
                            logging.debug(f"Response chunk: {repr(chunk)}")
                        except Exception:
                            logging.debug("Response chunk: <unreprable>")

                    # Keep previous streaming-print behavior intact
                    # Coerce the chunk to a plain mapping to avoid Pydantic attribute access
                    chunk_data = None
                    try:
                        if isinstance(chunk, dict):
                            chunk_data = chunk
                        elif hasattr(chunk, 'model_dump'):
                            chunk_data = chunk.model_dump()
                        elif hasattr(chunk, 'dict'):
                            chunk_data = chunk.dict()
                        else:
                            # Last resort: try to convert to dict safely
                            chunk_data = dict(chunk)
                    except Exception:
                        chunk_data = {}

                    message = chunk_data.get('message') if isinstance(chunk_data, dict) else None
                    content = ''
                    if isinstance(message, dict):
                        content = message.get('content', '') or ''
                    elif isinstance(message, str):
                        content = message

                    if content:
                        # On first content chunk, stop spinner and print prompt so output is readable
                        if not first_chunk_handled and not test_mode:
                            spinner.stop()
                            print(f"\033[1;36m{MODEL}>\033[0m ", end="")
                            first_chunk_handled = True
                        if not test_mode:
                            # Print content within the suppressed-warnings context to avoid churn
                            print(content, end="", flush=True)

            if DEBUG:
                logging.debug(f"Output: {state['full_response']}")
                logging.debug(f"Tool calls: {state['tool_calls']}")
                logging.debug(f"Parsing errors: {state['errors']}")

            if response_cut_off[0]:
                state['tool_calls'] = []

            # Ensure spinner stopped if no content chunks were received
            try:
                if not first_chunk_handled and not test_mode:
                    spinner.stop()
                    print(f"\033[1;36m{MODEL}>\033[0m ", end="")
            except Exception:
                pass

            if not stop_flag[0]:
                assistant_msg = {"role": "assistant", "content": state['full_response']}
                if state['tool_calls']:
                    assistant_msg["tool_calls"] = state['tool_calls']
                conversation_messages.append(assistant_msg)

            if state['tool_calls'] and not stop_flag[0]:
                # Filter out tool calls that have already been processed to avoid duplicate execution
                unprocessed_calls = []
                for tc in state['tool_calls']:
                    call_id = tc.get('id')
                    args_dict = tc['function'].get('arguments', {})
                    try:
                        import json as _json
                        key = (tc['function']['name'], _json.dumps(args_dict, sort_keys=True))
                    except Exception:
                        key = (tc['function']['name'], str(args_dict))
                    if (call_id and call_id in processed_tool_calls) or (key in processed_tool_calls):
                        if DEBUG:
                            logging.debug(f"Skipping already processed tool_call in stream: {tc}")
                        continue
                    unprocessed_calls.append(tc)

                if unprocessed_calls:
                    if DEBUG:
                        logging.debug(f"Processing tool_calls: {unprocessed_calls}")
                    process_tools(unprocessed_calls, selected_tool_names, retry_count)
                    # Recurse to continue after tool so subsequent tool calls in the injected stream are processed
                    stream_response(retry_count=retry_count, injected_stream=injected_stream, test_mode=test_mode)
                else:
                    if DEBUG:
                        logging.debug("No unprocessed tool_calls to process; skipping.")

            # If running in test_mode, return the parsed state for assertions
            if test_mode:
                return state

            # Ensure a trailing newline after streaming output for interactive cleanliness
            try:
                print("\n")
            except Exception:
                pass
        
        except Exception as e:
            if not test_mode:
                spinner.stop()
            err_str = str(e)
            if not test_mode:
                print(f"\nError: {err_str}")
                # Ensure newline after error message for a clean prompt
                try:
                    print("\n")
                except Exception:
                    pass
            if DEBUG:
                logging.error(f"Error: {err_str}")

            # Handle server-side malformed JSON / internal errors gracefully
            recoverable = any(sub in err_str.lower() for sub in ["invalid character", "unexpected end", "status code: 500", "500 internal", "unexpected token"])
            if recoverable and retry_count < 2:  # Allow 2 retries instead of 1
                # Append an informative system message and retry once
                msg = f"System: LLM response parsing failed ({err_str}). Retrying ({retry_count+1}/2)."
                if not test_mode:
                    print("\n\033[1;31m" + msg + "\033[0m")
                conversation_messages.append({"role": "system", "content": msg})
                time.sleep(0.5)
                # Retry streaming once
                return stream_response(retry_count=retry_count+1, injected_stream=injected_stream, test_mode=test_mode)
            else:
                conversation_messages.append({"role": "system", "content": f"Error contacting model: {err_str}"})
                if test_mode:
                    return {'errors': [err_str]}
                return
    
    # If in test mode (parsing-only tests), run stream_response synchronously and return the parsed state.
    # NOTE: This mode is intended for validating parsing logic only and should NOT be used to bypass
    # real external handler execution for integration/end-to-end tests.
    if test_mode:
        return stream_response(retry_count=0, injected_stream=injected_stream, test_mode=True)

    # Start threads
    listener_thread = threading.Thread(target=stop_listener, daemon=True)
    listener_thread.start()

    # Start the streaming thread, passing injected stream/test flags if provided
    stream_thread = threading.Thread(target=stream_response, kwargs={'injected_stream': injected_stream, 'test_mode': test_mode})
    stream_thread.start()
    stream_thread.join()

    # Stop the listener thread
    stop_flag[0] = True
    listener_thread.join()

    if response_cut_off[0]:
        print("\nResponse stopped by user.")

    print("\n")

def main():
    history_file = os.path.expanduser("~/.tmux_chat_history")
    try:
        readline.read_history_file(history_file)
    except FileNotFoundError:
        pass
    readline.set_history_length(1000)
    
    print(f"Ministral-3:3b Interactive Driver Ready.")
    if DEBUG:
        logging.info("Script started")
    while True:
        try:
            user_msg = input("\033[1;32mYou>\033[0m ")
            if user_msg.lower() in ['exit', 'quit']: break
            if user_msg.strip():  # Only add non-empty messages
                readline.add_history(user_msg)
            query_ollama(user_msg)
        except KeyboardInterrupt: break


# Testing helper: parse-only wrapper (DO NOT use this to bypass real external calls)
def query_ollama_test_wrapper(user_input, injected_stream):
    """Convenience wrapper to call query_ollama in test mode with an injected stream.

    NOTE: This helper should only be used for parsing/unit tests that validate stream parsing
    and should NOT be used to avoid calling real external services (e.g., Gemini). For end-to-end
    verification, invoke real handlers via `get_tool_handler(name)` with `execute=True`.
    """
    return query_ollama(user_input, test_mode=True, injected_stream=injected_stream)

if __name__ == "__main__":
    main()
