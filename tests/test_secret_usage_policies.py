import os
import re
import pathlib

TEST_DIR = pathlib.Path(__file__).parent

BAD_PATTERNS = [
    re.compile(r"context\s*\[\s*['\"]secrets['\"]\s*\]"),
    re.compile(r"context\s*=\s*\{\s*['\"]secrets['\"]"),
    re.compile(r"monkeypatch\.setenv\("),
    re.compile(r"os\.environ\[.*GEMINI_API_KEY.*\]\s*="),
    re.compile(r"os\.environ\[.*TERMINAL_BRAIN_GEMINI_KEY.*\]\s*=")
]


def test_tests_do_not_inject_secrets_or_env_vars():
    """Ensure test files don't inject secrets via context or set environment variables.

    This enforces the policy that tests must exercise the real implementation's
    secret-loading behavior (loading secrets.json) rather than bypassing it.
    """
    matches = []
    for path in TEST_DIR.rglob('*.py'):
        if path.name.startswith('test_'):
            text = path.read_text(encoding='utf-8')
            for pat in BAD_PATTERNS:
                if pat.search(text):
                    matches.append(f"{path}: matched pattern {pat.pattern}")

    assert not matches, "Found tests that inject secrets or set env vars:\n" + "\n".join(matches)
