import pytest

# Migration test removed per request — runtime must reflect configuration exactly.

@pytest.mark.skip(reason="migration test intentionally disabled; runtime must not remap configured wake_word")
def test_dummy_skip():
    pass
