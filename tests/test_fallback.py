import sys, os
import pytest

# Ensure project root is importable
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import tm_driver as tm
import tools


def test_try_fallback_action_baje_live():
    # This integration test uses real puppeteer_run and network access to fetch https://baje.us
    # It may be skipped if puppeteer or node isn't available.
    handler = tools.get_tool_handler('puppeteer_run')
    node_ok = True
    try:
        import subprocess
        rc = subprocess.run(['node', '-v'], capture_output=True, text=True)
        if rc.returncode != 0:
            node_ok = False
    except Exception:
        node_ok = False

    if not node_ok:
        pytest.skip('Node.js not available; skipping live fallback test')

    res = tm.try_fallback_action("Use a tool that can grab the first image on my site baje.us")
    assert isinstance(res, dict)
    assert res.get('action') == 'result'
    out = res.get('output')
    assert isinstance(out, dict)
    assert 'src' in out
    assert 'baje.us' in out['src']


def test_try_fallback_action_uses_curl_when_puppeteer_missing(monkeypatch):
    # Simulate puppeteer missing and curl_request returning HTML with an img
    monkeypatch.setattr(tm, 'get_tool_handler', lambda name: None if name == 'puppeteer_run' else tools.get_tool_handler(name))

    def fake_curl(args, context, execute=False):
        return {'action': 'result', 'output': '<html><body><img src="/images/test.jpg"/></body></html>'}

    monkeypatch.setattr(tools, 'get_tool_handler', lambda name: fake_curl if name == 'curl_request' else tools.get_tool_handler(name))

    res = tm.try_fallback_action('Please visit example.com and find the first image')
    assert isinstance(res, dict)
    assert res.get('action') == 'result'
    out = res.get('output')
    assert out.get('src').endswith('/images/test.jpg')
