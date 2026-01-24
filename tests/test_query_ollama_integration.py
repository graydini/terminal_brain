import pytest
import sys
import os
# Ensure project root is on sys.path so tests can import local modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tm_driver import query_ollama, query_ollama_test_wrapper, conversation_messages


def make_content_chunk(text):
    return {'message': {'content': text}}


def make_tool_call_obj(name, args=None):
    return {'message': {'tool_calls': {'function': {'name': name, 'arguments': args or {}}}}}


def test_query_ollama_with_injected_stream_basic():
    conversation_messages.clear()
    chunks = [
        make_content_chunk('Streaming part1 '),
        make_content_chunk('and part2.'),
        make_tool_call_obj('run_command', {'command': 'echo hi'})
    ]

    res = query_ollama_test_wrapper('test prompt', injected_stream=chunks)
    assert res['full_response'] == 'Streaming part1 and part2.'
    assert len(res['tool_calls']) == 1
    assert res['tool_calls'][0]['function']['name'] == 'run_command'
    assert res['errors'] == []


def test_query_ollama_with_malformed_tool_calls():
    conversation_messages.clear()
    chunks = [
        {'message': {'content': 'Partial answer'}},
        {'message': {'tool_calls': 'not a json'}}
    ]

    res = query_ollama_test_wrapper('test prompt 2', injected_stream=chunks)
    assert res['full_response'] == 'Partial answer'
    assert len(res['tool_calls']) == 0
    assert len(res['errors']) >= 1
