import time

import numpy as np


from voice import AudioLevelMeter


def test_meter_updates_from_audio_chunk(capsys):
    """Meter should become visible and advance spinner when given non-zero RMS.

    This simulates passing an int16 audio chunk (as produced by the recorder),
    computing RMS the same way the listen loop does, and ensuring the
    AudioLevelMeter responds.
    """
    m = AudioLevelMeter(width=10)

    # Force behavior in test environment (capsys replaces stdout which is not a TTY)
    m._is_tty = True
    m._last_print = 0.0

    # Create a synthetic audio chunk (int16) with non-zero energy
    audio_chunk = (np.ones(1600) * 1_000).astype(np.int16)
    rms = float(np.sqrt(np.mean(audio_chunk.astype(np.float32) ** 2)))

    # Call update and assert visible/spinner advanced
    m.update(rms)
    assert m._visible is True
    assert m._spinner_i >= 1

    # pulse() should clear the visible flag
    m.pulse()
    assert m._visible is False


def test_meter_ignores_silence(capsys):
    m = AudioLevelMeter(width=8)
    m._is_tty = True
    m._last_print = 0.0

    # silence -> rms zero -> meter still writes (shows -999 dB) but remains resilient
    m.update(0.0)
    assert m._visible is True
    assert m._spinner_i >= 1

    # clear() should hide the meter
    m.clear()
    assert m._visible is False
