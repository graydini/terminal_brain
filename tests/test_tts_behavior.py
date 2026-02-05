import os
from voice import VoiceConfig, VoiceController, TextToSpeech


def test_tts_default_is_off(tmp_path):
    cfg = VoiceConfig(config_path=str(tmp_path / 'vc.json'))
    assert cfg.tts_enabled is False


def test_speak_returns_false_when_not_initialized(tmp_path):
    cfg = VoiceConfig(config_path=str(tmp_path / 'v2.json'))
    tts = TextToSpeech(cfg)
    # not initialized -> speak should return False (no silent failures)
    assert tts.speak("hello world") is False


def test_speak_success_path_with_stubs(monkeypatch, tmp_path):
    cfg = VoiceConfig(config_path=str(tmp_path / 'v3.json'))
    vc = VoiceController(cfg)
    vc.initialize()
    # Simulate successful TTS initialization in environments without piper-tts
    vc.tts._initialized = True

    # Provide a fake _piper_voice that yields one short audio_chunk
    class DummyChunk:
        sample_channels = 1
        sample_width = 2
        sample_rate = 16000
        def __init__(self, arr):
            self.audio_float_array = arr

    import numpy as np
    fake_arr = (np.zeros(int(vc.config.sample_rate * 0.1), dtype=np.float32)).tolist()

    class FakePiper:
        def synthesize(self, text):
            yield DummyChunk(fake_arr)

    vc.tts._piper_voice = FakePiper()

    # Stub playback
    called = {'played': False}
    def fake_play(wav_path, blocking=True):
        called['played'] = True
        return True

    monkeypatch.setattr(vc.tts, '_play_audio', fake_play)
    res = vc.tts.speak('test', blocking=True)
    assert res is True
    assert called['played'] is True
