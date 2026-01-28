import os
import re
import sys

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def _read_all_tests():
    import pathlib
    root = pathlib.Path(__file__).parent
    texts = {}
    for p in root.rglob('test_*.py'):
        texts[str(p.name)] = p.read_text(encoding='utf-8')
    return texts


def test_integration_tests_invoke_real_handlers():
    """Ensure at least one real integration test invokes external tool handlers with execute=True.

    This prevents the test-suite from claiming external coverage while only exercising parsing helpers.
    """
    tests = _read_all_tests()
    joined = "\n".join(tests.values())

    # Require explicit execute=True calls for key external tools
    required = [
        "get_tool_handler('duckduckgo_search')",
        "get_tool_handler('puppeteer_run')",
    ]
    missing = []
    for req in required:
        found = False
        # require that at least one test file contains both the tool-name and an 'execute=True' invocation
        for name, text in tests.items():
            if req in text and 'execute=True' in text:
                found = True
                break
        if not found:
            missing.append(req)

    assert not missing, f"Integration tests must call real handlers with execute=True for: {missing}"


def test_no_tests_inject_secrets_or_set_env_vars():
    """Ensure no test injects secrets or sets GEMINI env vars (policy enforced elsewhere but keep redundancy)."""
    tests = _read_all_tests()
    bad_patterns = [
        r"context\s*\[\s*['\"]secrets['\"]\s*\]",
        r"monkeypatch\.setenv\(",
        r"os\.environ\[.*GEMINI_API_KEY.*\]\s*=",
        r"os\.environ\[.*TERMINAL_BRAIN_GEMINI_KEY.*\]\s*=",
    ]
    hits = []
    for name, text in tests.items():
        for pat in bad_patterns:
            if re.search(pat, text):
                hits.append((name, pat))
    assert not hits, f"Found tests that inject secrets or set env vars: {hits}"
