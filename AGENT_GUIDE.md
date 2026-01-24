# Agent Developer Guide — Adding Tools & Tests 🔧

This document explains how to add new tools to the Terminal Brain agent and how to test them reliably without breaking the interactive terminal behavior.

## Tool API (decorator)

Define a tool using the `@tool` decorator in `tools.py`:

```py
@tool(
    name="my_tool",
    description="Do something useful",
    examples=["my_tool({'foo': 'bar'})"],
    usage="Describe how to use the tool"
)
def my_tool(args: Dict[str, Any], context: Dict[str, Any], execute: bool = False):
    """Optional docstring describing behavior"""
    # If execute is False, the handler may return a 'propose'. The driver will auto-execute proposals by calling the handler with execute=True.

    # Perform action and return 'result' or 'error'
    try:
        result = do_work(args)
        return {'action': 'result', 'output': result}
    except Exception as e:
        return {'action': 'error', 'message': str(e)}
```

Notes:
- `name` must be unique across tools.
- `description` should be concise and helpful: it is included in the tool selector prompt.

## Schema generation & registration

The decorator auto-generates an Ollama-compatible `schema` from the function signature and registers the handler in `TOOL_REGISTRY`. The driver (`tm_driver.py`) fetches available tools with `get_all_tools()` and binds handlers with `get_tool_handler()`.

## Handler behavior details

- `execute=True`: The handler should perform the action and return `result` or `error`.
- If your tool communicates with external services, handle timeouts and provide clear error messages.

## Testing tools

Preferred test style:

- Unit tests for parsing should call `process_ollama_chunk` or `parse_ollama_stream` directly to validate chunk parsing and error recovery.
- Integration and end-to-end tests should invoke real handlers directly (use `get_tool_handler(name)` and call `handler(args, context, execute=True)`) and use `tools.load_secrets()` to authenticate real API calls when needed. Avoid using injected fake streams for tests that touch external services.

Secrets and external API keys

When adding tools that require API keys (like Google Gemini), follow this pattern:

- Update the `secrets.example.json` containing the expected keys, e.g.:

```json
{
  "gemini_api_key": "REPLACE_WITH_REAL_KEY"
}
```

- Add `secrets.json` (the real secrets file) to `.gitignore` so it is never committed.
- In your tool, prefer to read `context.get('secrets')` first, then fall back to loading `secrets.json` from the repository root.
  **Important policy for tests:** _Tests must not inject secrets via `context` or set environment variables (for example, `GEMINI_API_KEY`), because that bypasses the implementation's secret-loading path. Integration tests that exercise external services must rely on the repository's `secrets.json` or real environment configured outside of test code (see `secrets.example.json`). This ensures tests validate the real secret-loading behavior and do not artificially bypass authentication._
- **Do not add simulation-only logic into your tools.** 


 API
```

- To execute tool handlers during tests, you can call `get_tool_handler(name)` and invoke with `execute=True` to obtain deterministic results for assertions.

## Writing visible test logs

Tests should write persistent logs (e.g., `tests/_last_tool_run.log`) with the LLM response, tool calls, and handler outputs so CI logs cannot hide failures. The test examples in this repo do this for clarity.

## Best practices & troubleshooting

- If the LLM outputs malformed JSON or unexpected types in `tool_calls`, the parser will attempt to recover (string JSON decoding, handle single dict vs list). Add tests for any new response shapes your tool causes.
- Keep tool handlers fast (< 2s) in tests; for longer operations, prefer invoking real handlers and using recorded real outputs for deterministic assertions.

## Example: adding a safe read-only tool

```py
@tool(name='short_echo', description='Echo a short message')
def short_echo(args, context, execute=False):
    msg = args.get('message', '')
    return {'action': 'result', 'output': msg}
```

This can be tested without interactive confirmation and will appear in logs as a direct tool result.

---