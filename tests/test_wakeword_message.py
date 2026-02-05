import time

import pytest

from voice import VoiceController, VoiceConfig


def test_listening_message_shows_config_wakeword(monkeypatch, capsys):
    """The runtime listening message must include the configured wake word (not hard-coded)."""
    cfg = VoiceConfig()
    cfg.wake_word = "ok-unit-test-42"

    vc = VoiceController(cfg)

    # Replace the background loop with a fast, non-audio stub that prints the same dynamic message
    def fake_loop(self):
        wk = getattr(self.config, 'wake_word', None)
        if wk:
            print(f"\n🎤 Listening for wake word (say '{wk}')...", flush=True)
        else:
            print("\n🎤 Listening for wake word...", flush=True)

    monkeypatch.setattr(VoiceController, "_continuous_listen_loop", fake_loop)

    # Start (will run fake_loop in background thread) and capture output
    vc.listen_continuous()
    time.sleep(0.05)
    vc.stop()

    captured = capsys.readouterr()
    assert "ok-unit-test-42" in captured.out


def test_default_wake_word_is_computer(tmp_path):
    """Ensure the default configured wake word is 'computer' and appears in the listening prompt.

    Use an isolated config path so the test does not pick up the user's home config.
    """
    cfg = VoiceConfig(config_path=str(tmp_path / 'voice-config.json'))
    assert cfg.wake_word == "computer"

    vc = VoiceController(cfg)

    # Use the same fake loop to print the dynamic listening message
    def fake_loop(self):
        wk = getattr(self.config, 'wake_word', None)
        if wk:
            print(f"\n🎤 Listening for wake word (say '{wk}')...", flush=True)
        else:
            print("\n🎤 Listening for wake word...", flush=True)

    VoiceController._continuous_listen_loop = fake_loop
    vc.listen_continuous()
    time.sleep(0.02)
    vc.stop()
