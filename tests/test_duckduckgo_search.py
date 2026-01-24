import sys, os
import pytest

# Ensure project root is importable (tests are executed from workspace root)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tools


def test_duckduckgo_tool_registered():
    assert 'duckduckgo_search' in tools.TOOL_REGISTRY


def test_duckduckgo_search_propose():
    handler = tools.get_tool_handler('duckduckgo_search')
    res = handler({'query': 'openai'}, context={}, execute=False)
    assert isinstance(res, dict)
    assert res.get('action') == 'propose'
    assert 'proposal' in res


def test_duckduckgo_search_execute():
    # Skip if package isn't available
    try:
        import duckduckgo_search  # noqa: F401
    except Exception:
        pytest.skip('duckduckgo-search package not installed')

    handler = tools.get_tool_handler('duckduckgo_search')
    res = handler({'query': 'python programming', 'max_results': 2}, context={}, execute=True)
    assert isinstance(res, dict)
    assert res.get('action') in ('result', 'error')
    if res.get('action') == 'result':
        out = res.get('output')
        assert isinstance(out, list)
        assert len(out) <= 2
        if len(out) > 0:
            first = out[0]
            assert isinstance(first, dict)
            assert 'title' in first or 'href' in first
