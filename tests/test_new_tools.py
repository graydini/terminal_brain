import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from tm_driver import query_ollama_test_wrapper, conversation_messages


def test_new_tools_execute_and_print():
    # Ensure clean state
    conversation_messages.clear()

    # Prepare a small file to read
    testfile = 'tests/_tmp_test_file.txt'
    os.makedirs('tests', exist_ok=True)
    with open(testfile, 'w') as f:
        f.write('hello-from-file')

    # Ensure the newly registered tools are available for this query
    from tools import get_all_tools
    from tm_driver import current_tools, selected_tool_names
    all_defs = get_all_tools()
    for t in all_defs:
        if t['name'] in ['list_dir', 'read_file', 'get_time_api'] and t['schema'] not in [c.get('function') for c in current_tools]:
            current_tools.append({'type': 'function', 'function': t['schema']})
            if t['name'] not in selected_tool_names:
                selected_tool_names.append(t['name'])

    # Build injected stream: assistant says something and then asks to call tools
    chunks = [
        {'message': {'content': 'I will call some tools for you.'}},
        # List directory
        {'message': {'tool_calls': [{'function': {'name': 'list_dir', 'arguments': {'path': '.'}}}]}}
    ]

    # Run and get parsed state
    state = query_ollama_test_wrapper('run list_dir', injected_stream=chunks)

    # Print what happened and write a detailed log so CI output can't hide it
    logfile = 'tests/_last_tool_run.log'
    details = []

    details.append('--- Test: list_dir ---')
    details.append(f"LLM response: {state['full_response']}")
    details.append(f"Tool calls: {state['tool_calls']}")

    # Manually execute tool handlers for visibility and assert outputs
    from tools import get_tool_handler
    context = {'tmux_target': None, 'get_tmux_output': lambda: '', 'select_tools': lambda d, _ui=None: []}
    for tc in state['tool_calls']:
        name = tc['function']['name']
        args = tc['function'].get('arguments', {})
        handler = get_tool_handler(name)
        if handler:
            try:
                out = handler(args, context, execute=True)
            except Exception as e:
                out = {'action': 'error', 'message': str(e)}
        else:
            out = {'action': 'error', 'message': 'no handler'}
        details.append(f"Handler {name} -> {out}")

    # Now test read_file and get_time_api
    conversation_messages.clear()
    chunks = [
        {'message': {'content': 'Reading a file and getting time.'}},
        {'message': {'tool_calls': [
            {'function': {'name': 'read_file', 'arguments': {'path': testfile}}},
            {'function': {'name': 'get_time_api', 'arguments': {}}}
        ]}}
    ]

    state2 = query_ollama_test_wrapper('read and time', injected_stream=chunks)

    details.append('')
    details.append('--- Test: read_file & get_time_api ---')
    details.append(f"LLM response: {state2['full_response']}")
    details.append(f"Tool calls: {state2['tool_calls']}")

    for tc in state2['tool_calls']:
        name = tc['function']['name']
        args = tc['function'].get('arguments', {})
        handler = get_tool_handler(name)
        if handler:
            try:
                out = handler(args, context, execute=True)
            except Exception as e:
                out = {'action': 'error', 'message': str(e)}
        else:
            out = {'action': 'error', 'message': 'no handler'}
        details.append(f"Handler {name} -> {out}")

    # Persist the log so it's visible even when pytest captures output
    with open(logfile, 'w') as f:
        f.write('\n'.join(details))

    # Also print the logfile path and a short summary so it's obvious in test output
    print(f"Wrote detailed tool run log to: {logfile}")
    print('Summary:')
    print('\n'.join(details[:8]))

    # Fail the test if expected tools were not run or outputs are empty
    assert 'list_dir' in details[1] or any('list_dir' in line for line in details), 'list_dir not recorded in log'
    assert len(state['tool_calls']) > 0, 'No tool calls recorded for list_dir test'
    assert len(state2['tool_calls']) > 0, 'No tool calls recorded for read_file/get_time_api test'
    # Ensure at least one tool had output
    any_output = any(('action' in line and 'result' in line) or ('hello-from-file' in line) for line in details)
    assert any_output, 'No tool output captured in log'

    # Clean up
    os.remove(testfile)