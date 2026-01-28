import sys, os, json
import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tm_driver as tm


class DummyResp:
    def __init__(self, status, text='', js=None):
        self.status_code = status
        self._text = text
        self._js = js

    @property
    def text(self):
        return self._text

    def json(self):
        if self._js is None:
            raise ValueError('no json')
        return self._js


def test_check_model_on_remote_model_not_found(monkeypatch):
    base = 'http://example.invalid:11434'

    def fake_post(url, json=None, timeout=0):
        return DummyResp(404, js={'error': "model 'ministral-3:8b' not found"})

    monkeypatch.setattr('requests.post', fake_post)
    with pytest.raises(RuntimeError) as ei:
        tm._check_model_on_remote('ministral-3:8b', base)
    assert 'not found' in str(ei.value).lower()


def test_check_model_on_remote_success(monkeypatch):
    base = 'http://example.invalid:11434'

    def fake_post(url, json=None, timeout=0):
        return DummyResp(200, js={'candidates': [{'content': {'parts': ['ok']}}]})

    monkeypatch.setattr('requests.post', fake_post)
    # Should not raise
    tm._check_model_on_remote('ministral-3:8b', base)


def test_check_model_on_remote_retries_on_transient_errors(monkeypatch):
    """If the first few requests time out or return 5xx, the function should retry and eventually succeed."""
    base = 'http://example.invalid:11434'
    import requests as _requests

    calls = {'n': 0}

    def fake_post(url, json=None, timeout=0):
        calls['n'] += 1
        if calls['n'] <= 2:
            raise _requests.exceptions.ConnectTimeout('connect timed out')
        return DummyResp(200, js={'candidates': [{'content': {'parts': ['ok']}}]})

    monkeypatch.setattr('requests.post', fake_post)

    # Should succeed after transient errors
    tm._check_model_on_remote('ministral-3:8b', base)
    assert calls['n'] == 3


def test_check_model_on_remote_retries_on_5xx_then_succeeds(monkeypatch):
    base = 'http://example.invalid:11434'
    calls = {'n': 0}

    def fake_post(url, json=None, timeout=0):
        calls['n'] += 1
        if calls['n'] <= 2:
            return DummyResp(502, text='bad gateway')
        return DummyResp(200, js={'candidates': [{'content': {'parts': ['ok']}}]})

    monkeypatch.setattr('requests.post', fake_post)
    tm._check_model_on_remote('ministral-3:8b', base)
    assert calls['n'] == 3


def test_configure_ollama_from_secrets_raises_on_missing_model(monkeypatch, tmp_path):
    # Simulate secrets containing an address but remote reports model missing
    monkeypatch.setattr('tools.load_secrets', lambda: {'ollama_address': '192.0.2.5'})

    def fake_post(url, json=None, timeout=0):
        return DummyResp(404, js={'error': "model 'ministral-3:8b' not found"})

    monkeypatch.setattr('requests.post', fake_post)

    tm._OLLAMA_BASE_URL = None
    with pytest.raises(RuntimeError) as ei:
        tm.configure_ollama_from_secrets()
    assert 'not found' in str(ei.value).lower()
