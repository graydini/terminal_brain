import io
import sys

from tm_driver import StreamingTextFormatter


def capture_formatter_output(text, width=60):
    fmt = StreamingTextFormatter()
    fmt._term_width = width
    buf = io.StringIO()
    old = sys.stdout
    try:
        sys.stdout = buf
        fmt.write(text)
        fmt.flush()
        return buf.getvalue()
    finally:
        sys.stdout = old


def test_prose_does_not_produce_excess_leading_spaces():
    s = ("I'm doing great, thanks for asking! How about you? Anything     "
         "interesting you'd like to tackle today? I'm ready to help with anything—just "
         "let me know! 😊")
    out = capture_formatter_output(s, width=50)
    # No non-code line should start with more than one leading space
    for ln in out.splitlines():
        if not ln.startswith('    ') and not ln.startswith('>') and not ln.startswith('```'):
            assert not ln.startswith('  '), f"Found excessive indent in line: {ln!r}"


def test_preserves_preformatted_blocks():
    code = "    def hello():\n        return 1\n"
    out = capture_formatter_output(code, width=40)
    # preformatted code lines must keep their leading 4 spaces
    assert any(ln.startswith('    def hello') for ln in out.splitlines())


def test_prompt_prefix_and_continuation_indent():
    # Simulate the driver printing the model prompt and streaming a long reply
    model = 'ministral-3:8b'
    prompt = f"\033[1;36m{model}>\033[0m "
    long = (
        "I\u2019m here to help you with anything you need\u2014whether it\'s "
        "solving problems, managing systems, fetching data, or automating tasks! Right "
        "now, I\'m ready to use tools to assist you with whatever you throw my way."
    )
    fmt = StreamingTextFormatter(indent_width=len(model) + 3)
    fmt._term_width = 60

    import io, sys
    buf = io.StringIO(); old = sys.stdout; sys.stdout = buf
    try:
        # print prompt prefix (as driver does) then stream content
        sys.stdout.write(prompt)
        fmt.write(long)
        fmt.flush()
    finally:
        sys.stdout = old

    out = buf.getvalue().splitlines()
    # First line should start with the prompt prefix
    assert out[0].startswith(prompt)
    # Continuation lines should be indented by at most indent_width (not massively)
    for ln in out[1:]:
        # code blocks or list lines may start with 4+ spaces; prose should start near column 0 + indent
        assert not ln.startswith(' ' * (len(model) + 20)), f"Found excessive indent: {ln!r}"
    # The last printed line should be newline-terminated (so prompt appears on new line)
    assert buf.getvalue().endswith('\n')
