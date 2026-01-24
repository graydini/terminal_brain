import json
import pytest
import sys
import os
# Ensure project root is on sys.path so tests can import local modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tm_driver import parse_ollama_stream


def test_basic_parsing():
    chunks = [
        {'message': {'content': 'Hello '}},
        {'message': {'content': 'World'}},
        {'message': {'tool_calls': [{'function': {'name': 'run_command', 'arguments': {'command': 'echo hi'}}}]}}
    ]

    res = parse_ollama_stream(chunks)
    assert res['full_response'] == 'Hello World'
    assert len(res['tool_calls']) == 1
    assert res['tool_calls'][0]['function']['name'] == 'run_command'
    assert res['errors'] == []


def test_tool_calls_as_dict():
    chunks = [
        {'message': {'content': 'OK'}},
        {'message': {'tool_calls': {'function': {'name': 'curl_request', 'arguments': {'url': 'https://time.google.com'}}}}}
    ]
    res = parse_ollama_stream(chunks)
    assert res['full_response'] == 'OK'
    assert len(res['tool_calls']) == 1
    assert res['tool_calls'][0]['function']['name'] == 'curl_request'


def test_tool_calls_string_json():
    tc = json.dumps([{'function': {'name': 'run_command', 'arguments': {'command': 'date'}}}])
    chunks = [{'message': {'tool_calls': tc}}]
    res = parse_ollama_stream(chunks)
    assert len(res['tool_calls']) == 1
    assert res['errors'] == []


def test_tool_calls_malformed_string():
    chunks = [{'message': {'tool_calls': "not valid json"}}]
    res = parse_ollama_stream(chunks)
    assert len(res['tool_calls']) == 0
    assert len(res['errors']) >= 1


def test_unexpected_tool_calls_type():
    chunks = [{'message': {'tool_calls': 12345}}]
    res = parse_ollama_stream(chunks)
    assert len(res['tool_calls']) == 0
    assert any('Unrecognized tool_calls type' in e for e in res['errors'])
