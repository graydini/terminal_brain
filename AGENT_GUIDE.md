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
    # If execute is False, return a 'propose' to request confirmation in interactive mode.
    if not execute:
        proposal = f"do something with {args.get('foo')}"
        return {'action': 'propose', 'proposal': proposal}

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
- Tools should avoid destructive behavior without explicit confirm/consent — use `propose` when appropriate.

## Schema generation & registration

The decorator auto-generates an Ollama-compatible `schema` from the function signature and registers the handler in `TOOL_REGISTRY`. The driver (`tm_driver.py`) fetches available tools with `get_all_tools()` and binds handlers with `get_tool_handler()`.

## Handler behavior details

- `execute=False`: The handler should return `propose` or `add_tools` if it wants the agent to continue in interactive mode, or `result` when the tool is read-only and safe to run immediately in test flows.
- `execute=True`: The handler should perform the action and return `result` or `error`.
- If your tool communicates with external services, handle timeouts and provide clear error messages.
- Keep handlers deterministic and idempotent where possible — makes testing easier.

## Testing tools

Preferred test style uses the existing `query_ollama_test_wrapper` to inject response chunks and verify the parsed state:

- Unit test for parser: add cases in `tests/test_parse_ollama_stream.py` using `process_ollama_chunk` directly.
- Integration-style test: create an injected stream that contains assistant content and a `tool_calls` field. Example:

```py
chunks = [
    {'message': {'content': 'I will call my_tool'}},
    {'message': {'tool_calls': [{'function': {'name': 'my_tool', 'arguments': {'foo': 'bar'}}}]}}
]
state = query_ollama_test_wrapper('do my tool', injected_stream=chunks)
# state contains: 'full_response', 'tool_calls', 'errors'
```

- To execute tool handlers during tests, you can call `get_tool_handler(name)` and invoke with `execute=True` to obtain deterministic results for assertions.

## Writing visible test logs

Tests should write persistent logs (e.g., `tests/_last_tool_run.log`) with the LLM response, tool calls, and handler outputs so CI logs cannot hide failures. The test examples in this repo do this for clarity.

## Best practices & troubleshooting

- If the LLM outputs malformed JSON or unexpected types in `tool_calls`, the parser will attempt to recover (string JSON decoding, handle single dict vs list). Add tests for any new response shapes your tool causes.
- If a tool requires confirmation, return `propose` and avoid performing actions unless `execute=True` is passed by the driver.
- Keep tool handlers fast (< 2s) in tests; for longer operations, consider mocking or simulating expected outputs.

## Example: adding a safe read-only tool

```py
@tool(name='short_echo', description='Echo a short message')
def short_echo(args, context, execute=False):
    msg = args.get('message', '')
    return {'action': 'result', 'output': msg}
```

This can be tested without interactive confirmation and will appear in logs as a direct tool result.

---

If you want, I can add a sample `CONTRIBUTING.md` or a template test file for new tools to make contributions easier.