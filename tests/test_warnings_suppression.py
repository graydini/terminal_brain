import sys, os
import warnings

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tm_driver as tm


def test_no_model_fields_warning_on_propose(monkeypatch):
    # Ensure duckduckgo_search is selectable for this test
    if 'duckduckgo_search' not in tm.selected_tool_names:
        tm.selected_tool_names.append('duckduckgo_search')

    # Built-in stream that causes a duckduckgo_search tool call
    injected_stream = [
        {'message': {'content': '', 'tool_calls': [
            {'function': {'name': 'duckduckgo_search', 'arguments': {'query': 'Bill Johnson', 'max_results': 1}}}
        ]}}
    ]

    # Capture warnings during the execution
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        state = tm.query_ollama_test_wrapper('Search Bill Johnson', injected_stream)

    # Ensure function ran and returned state
    assert isinstance(state, dict)

    # Assert no warnings mentioning 'model_fields' were emitted
    matches = [str(x.message) for x in w if 'model_fields' in str(x.message)]
    assert not matches, f"Found model_fields warnings: {matches}"
