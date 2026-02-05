import io
import sys
import tm_driver


def test_reflow_last_output_formats_and_terminates_newline():
    tm_driver.last_terminal_output = (
        "This is a long assistant reply intended to test the reflow functionality. "
        "It should be wrapped to terminal width, continuation lines should be indented, "
        "and the final flush should leave the cursor on a new line so the prompt shows."
    )
    buf = io.StringIO(); old = sys.stdout; sys.stdout = buf
    try:
        tm_driver.reflow_last_output()
    finally:
        sys.stdout = old
    out = buf.getvalue()
    assert out.startswith('\033[1;36m')
    assert out.endswith('\n')
    # no huge leading indents on continuation lines
    for ln in out.splitlines()[1:]:
        assert not ln.startswith(' ' * 50)
