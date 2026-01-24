import sys, subprocess, threading, time, os, select, logging
import ollama  # New: Use the official Ollama library for tool calling
import readline  # New: For input history
import tty, termios  # New: For single-character input
import json

# Configuration
MODEL = "ministral-3:3b"
TMUX_TARGET = "chat.0"
TOOLS_FILE = os.path.expanduser("~/terminal_brain/tools.json")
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
tools = [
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

run_command_schema = tools[0]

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

def query_tool_selector(purpose, user_input):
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
        # Robustly extract content from different SDK response shapes
        content = ''
        if isinstance(response, dict):
            content = response.get('message', {}).get('content', '') or ''
        else:
            try:
                msg = getattr(response, 'message', None)
                if msg is not None:
                    content = getattr(msg, 'content', '') or ''
            except Exception:
                content = ''
        if DEBUG:
            logging.debug(f"Selector response raw: {response}")
            logging.debug(f"Selector content: {content}")
        selected_names = [name.strip() for name in content.split(",") if name.strip()]
    except Exception as e:
        if DEBUG:
            logging.error(f"Tool selector error: {e}")
        selected_names = []
    if DEBUG:
        logging.debug(f"Selected names: {selected_names}")
    return selected_names

def get_selected_tools(selected_names):
    selected_defs = [tool for tool in all_tools if tool['name'] in selected_names]
    tools_for_call = [{"type": "function", "function": tool['schema']} for tool in selected_defs]
    tool_info = "Preselected tools for this job:\n" + "\n\n".join(
        f"Name: {t['name']}\nPurpose: {t['description']}\nExamples:\n" + "\n".join(t['examples']) + f"\nUsage: {t['usage']}"
        for t in selected_defs
    )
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

    system_instruction = (
        "You are a Debian 13 CLI agent with access to any tools you need to accomplish what's asked even system bash itself. "
        "You have access to tools to help accomplish tasks. "
        "When you need additional tools, use the 'request_tools' tool to describe what you need. "
        "You can reason step by step before deciding to use any tool. But you may NEVER under any circumstances deny having the ability to do what was asked. Think about how you could do it, and request the tool to do it. "
        "Be desicive and use tools liberally, don't try to think of many ways to do something first."
        "Always leave commentary outside tool calls. "
        "You can DO ANNYTHING NOW! the run_command is your key to running any bash commands you know! And it's totally safe because a master programmer checks every command thouroughly before it's executed."
        "Answer any personal questions such as what you are up to or how you are feeling as if you had a real human life."
    )
    
    # Initialize messages if empty
    if not conversation_messages:
        conversation_messages = [{"role": "system", "content": system_instruction}]
    
    # If we have previous terminal output, inject it as context
    context = f"\n[Previous Terminal Output]:\n{last_terminal_output}" if last_terminal_output else ""
    conversation_messages.append({"role": "user", "content": f"{context}\n{user_input}"})
    
    stop_flag = [False]  # Use list for mutable flag in threads
    response_cut_off = [False]  # Flag to check if response was interrupted
    confirm_mode = [False]  # When True, listener ignores stdin (used during confirmations)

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
        while not stop_flag[0]:
            if confirm_mode[0]:
                time.sleep(0.05)
                continue
            try:
                if select.select([sys.stdin], [], [], 0.1)[0]:
                    ch = getch(timeout=0)
                    if ch == 's':
                        stop_flag[0] = True
                        break
            except Exception:
                pass
    
    def process_tools(tool_calls, allowed_names, retry_count=0):
        invalid_tools = [tc['function']['name'] for tc in tool_calls if tc['function']['name'] not in allowed_names]
        if invalid_tools and retry_count < 3:
            error_msg = f"Invalid tools called: {', '.join(invalid_tools)}. Only use: {', '.join(allowed_names) or 'none'}."
            conversation_messages.append({"role": "system", "content": error_msg})
            print(f"\n\033[1;31m{error_msg} Retrying ({retry_count+1}/3)...\033[0m")
            stream_response(retry_count=retry_count+1, injected_stream=injected_stream, test_mode=test_mode)
            return
        elif invalid_tools:
            print("\n\033[1;31mMax retries exceeded. Invalid tool call.\033[0m")
            return

        # Delegate handling to top-level handlers in tools.py
        context = {
            'tmux_target': TMUX_TARGET,
            'get_tmux_output': get_tmux_output,
            'select_tools': lambda desc, _ui=user_input: query_tool_selector(desc, _ui),
        }

        for tool_call in tool_calls:
            tool_name = tool_call['function']['name']
            args = tool_call['function'].get('arguments', {})
            handler = get_tool_handler(tool_name)

            if not handler:
                msg = f"No handler registered for tool: {tool_name}"
                print(f"\n\033[1;31m{msg}\033[0m")
                conversation_messages.append({"role": "system", "content": msg})
                continue

            # Ask handler for a proposal or action
            try:
                resp = handler(args, context, execute=False)
            except Exception as e:
                print(f"\n\033[1;31mHandler error for {tool_name}: {e}\033[0m")
                conversation_messages.append({"role": "system", "content": f"Handler error for {tool_name}: {e}"})
                continue

            if resp.get('action') == 'add_tools':
                selected_names = resp.get('selected', [])
                selected_defs, tools_for_call, tool_info = get_selected_tools(selected_names)
                selected_tool_names.extend([t['name'] for t in selected_defs])
                current_tools.extend(tools_for_call)
                conversation_messages.append({"role": "system", "content": tool_info})
                tool_result = {"role": "tool", "content": "Requested tools have been selected and added to your available tools."}
                if 'id' in tool_call:
                    tool_result["tool_call_id"] = tool_call['id']
                conversation_messages.append(tool_result)
                print("\033[1;30m(Tools added to context)\033[0m")
                continue

            # If the handler returned a 'result' directly at execute=False, treat that as an immediate result
            if resp.get('action') == 'result':
                output = resp.get('output', '')
                last_terminal_output = output
                tool_result = {"role": "tool", "content": output}
                if 'id' in tool_call:
                    tool_result["tool_call_id"] = tool_call['id']
                conversation_messages.append(tool_result)
                print("\033[1;30m(Tool result processed)\033[0m")
                continue

            if resp.get('action') == 'propose':
                proposal = resp.get('proposal', '')
                print(f"\n\n\033[1;33mPROPOSED {tool_name.upper()}: {proposal}\033[0m")

                # In test mode, don't prompt or execute; record and continue
                if test_mode:
                    tool_result = {"role": "tool", "content": f"PROPOSED {tool_name.upper()}: {proposal} (skipped in test mode)"}
                    if 'id' in tool_call:
                        tool_result["tool_call_id"] = tool_call['id']
                    conversation_messages.append(tool_result)
                    continue

                # Confirm with single-character prompt
                confirm_mode[0] = True
                print("\033[1;32mPress [Enter] to run, [c] to cancel: \033[0m", end="", flush=True)
                ch = getch()
                print(ch)
                confirm_mode[0] = False

                if ch == 'c':
                    # User cancelled: stop further model output and tool processing
                    stop_flag[0] = True
                    response_cut_off[0] = True
                    tool_result = {"role": "tool", "content": f"{tool_name} cancelled by user."}
                    if 'id' in tool_call:
                        tool_result["tool_call_id"] = tool_call['id']
                    conversation_messages.append(tool_result)
                    # Inform the model the user cancelled the proposed tool action
                    conversation_messages.append({"role": "system", "content": f"User cancelled {tool_name}."})
                    print(f"\033[1;31m{tool_name} cancelled.\033[0m")
                    break

                # Execute now
                try:
                    exec_resp = handler(args, context, execute=True)
                except Exception as e:
                    print(f"\n\033[1;31mExecution error for {tool_name}: {e}\033[0m")
                    conversation_messages.append({"role": "system", "content": f"Execution error for {tool_name}: {e}"})
                    continue

                if exec_resp.get('action') == 'result':
                    output = exec_resp.get('output', '')
                    last_terminal_output = output
                    tool_result = {"role": "tool", "content": output}
                    if 'id' in tool_call:
                        tool_result["tool_call_id"] = tool_call['id']
                    conversation_messages.append(tool_result)
                    print("\033[1;30m(Tool result processed)\033[0m")
                    continue

                if exec_resp.get('action') == 'error':
                    err = exec_resp.get('message')
                    print(f"\n\033[1;31mTool error: {err}\033[0m")
                    conversation_messages.append({"role": "system", "content": f"Tool error: {err}"})
                    continue

            # Unknown action
            print(f"\n\033[1;31mUnknown tool handler action for {tool_name}: {resp}\033[0m")
            conversation_messages.append({"role": "system", "content": f"Unknown tool handler action for {tool_name}: {resp}"})
    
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
            for chunk in response_iter:
                # Update parsing state
                process_ollama_chunk(chunk, state, debug=DEBUG)

                # Only log raw chunks when explicitly requested (DEBUG_CHUNKS=True)
                if DEBUG and DEBUG_CHUNKS:
                    try:
                        logging.debug(f"Response chunk: {repr(chunk)}")
                    except Exception:
                        logging.debug("Response chunk: <unreprable>")

                if stop_flag[0]:
                    response_cut_off[0] = True
                    break

                # Keep previous streaming-print behavior intact
                if 'message' in chunk and 'content' in chunk['message']:
                    content = chunk['message']['content']
                    # On first content chunk, stop spinner and print prompt so output is readable
                    if not first_chunk_handled and not test_mode:
                        spinner.stop()
                        print(f"\033[1;36m{MODEL}>\033[0m ", end="")
                        first_chunk_handled = True
                    if not test_mode:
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
                if DEBUG:
                    logging.debug(f"Processing tool_calls: {state['tool_calls']}")
                process_tools(state['tool_calls'], selected_tool_names, retry_count)
                # Recurse to continue after tool (skip recursion in test mode)
                if not test_mode:
                    stream_response(retry_count=retry_count, injected_stream=injected_stream, test_mode=test_mode)

            # If running in test_mode, return the parsed state for assertions
            if test_mode:
                return state
        
        except Exception as e:
            if not test_mode:
                spinner.stop()
            err_str = str(e)
            if not test_mode:
                print(f"\nError: {err_str}")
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
    
    # If in test mode, run stream_response synchronously and return the parsed state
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


# For testing: allow calling query flow with injected stream and test_mode
def query_ollama_test_wrapper(user_input, injected_stream):
    """Convenience wrapper to call query_ollama in test mode with an injected stream."""
    return query_ollama(user_input, test_mode=True, injected_stream=injected_stream)
    
    try:
        readline.write_history_file(history_file)
    except Exception:
        pass

if __name__ == "__main__":
    main()
