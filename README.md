# Terminal Brain — CLI Agent

**Terminal Brain** is a small CLI assistant that uses an LLM with a decorator-based tool framework to run system commands and helper tools in a controlled, testable way.

✅ **Highlights**
- Decorator-based tool registry (`@tool`) in `tools.py` — define tool metadata and handler in one place.
- `tm_driver.py` drives an interactive session (tmux-friendly) and supports a non-interactive `test_mode` with injected streams for unit testing.
- Robust incremental stream parsing with `process_ollama_chunk` and `parse_ollama_stream` to handle malformed LLM responses.
- Tests under `tests/` demonstrate parsing, injected-stream integration, and tool behavior.

## Quickstart

Requirements:
- Python 3.10+
- `pytests` installed (system package or in venv) — we used `python3-pytest` on Debian/Ubuntu.

Run interactive driver:

```bash
python tm_driver.py
```

Run the test suite:

```bash
pytest -q
```

Important test helpers:
- `query_ollama_test_wrapper(user_input, injected_stream)` — runs the normal query flow with a provided sequence of mocked Ollama response chunks and returns parsed state (no terminal IO).
- Logs: some tests write `tests/_last_tool_run.log` with detailed tool outputs.

## Project layout

- `tm_driver.py` — main interactive driver and stream handling
- `tools.py` — decorator-based tool registry and example tools
- `tests/` — unit and integration-style tests (parsing, injected streams, tool tests)

## Tool semantics

Tool handlers are functions with the signature:

```py
def my_tool(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    ...
```

Return values:
- `{'action': 'propose', 'proposal': '<text>'}` — ask the user to confirm running something (interactive).
- `{'action': 'result', 'output': '<text>'}` — tool result (can be returned immediately in test mode or for read-only tools).
- `{'action': 'add_tools', 'selected': [...], 'message': '...'} ` — used by `request_tools` helper.
- `{'action': 'error', 'message': '...'} ` — error state.

## Testing

- Use `query_ollama_test_wrapper` to inject a stream of chunks (`{'message': {'content': '...'}}` and `{'message': {'tool_calls': ...}}`) and assert on returned parsed state (full_response, tool_calls, errors).
- Tests must ensure the new tool is added to `current_tools` and `selected_tool_names` if the test expects to call it.

## Contributing

- Add tools via `@tool(...)` in `tools.py` (see `Agent Developer Guide` for details).
- Add tests that exercise both parsing and handler execution using injected streams and `query_ollama_test_wrapper`.

---

For more detailed developer guidance about how to author and test tools, see `AGENT_GUIDE.md`.