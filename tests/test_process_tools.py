import sys, os
import json
import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tm_driver as tm
import tools


def test_process_tools_handles_immediate_result_and_propose():
    # Reset global conversation messages to clean state
    tm.conversation_messages = []

    # Ensure 'list_dir' is selectable for this test (simulates selector choosing needed tool)
    if 'list_dir' not in tm.selected_tool_names:
        tm.selected_tool_names.append('list_dir')

    # Create an injected stream that includes a tool call for list_dir
    injected_stream = [
        {'message': {'content': '','tool_calls': [
            {'function': {'name': 'list_dir', 'arguments': {'path': '.'}}}
        ]}}
    ]

    # Run query_ollama in test_mode with injected stream; should not raise
    state = tm.query_ollama_test_wrapper("Test", injected_stream)
    assert isinstance(state, dict)

    # After processing, conversation_messages should contain an assistant message and a tool output
    found_tool_output = any(m.get('role') == 'tool' for m in tm.conversation_messages)
    assert found_tool_output, f"Expected a tool output in conversation_messages, got: {tm.conversation_messages}"
