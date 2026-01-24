import sys, os
import json
import pytest

# Ensure project root is importable (tests are executed from workspace root)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tools


def test_load_secrets_reads_repo_file():
    # Ensure the repo secrets.json exists and contains gemini_api_key
    repo_root = os.path.dirname(os.path.abspath(tools.__file__))
    path = os.path.join(repo_root, 'secrets.json')
    assert os.path.exists(path), f"secrets.json not found at {path}"
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    assert 'gemini_api_key' in data and data['gemini_api_key'], "secrets.json missing gemini_api_key"

    # load_secrets should return the same key when no context is provided
    loaded = tools.load_secrets()
    assert isinstance(loaded, dict)
    assert loaded.get('gemini_api_key') == data['gemini_api_key']
