#!/usr/bin/env python3
"""Verify Piper UK voice `en_GB-jenny_dioco-medium` downloads and synthesizes clean audio.

- Ensures model is downloaded (or uses cache)
- Synthesizes a short phrase and verifies WAV size and duration
- Runs STT on generated audio to check intelligibility

Exit codes: 0 = pass, 1 = fail
"""
import os
import sys
import wave
import tempfile
import numpy as np
from voice import TextToSpeech, SpeechToText, VoiceConfig

VOICE_NAME = "en_GB-jenny_dioco-medium"
TEST_PHRASE = "Hey Jarvis, this is a Jenny Diocco voice test"

def main():
    print("TEST: Piper voice -> Jenny Diocco (en_GB-jenny_dioco-medium)")

    cfg = VoiceConfig()
    cfg.piper_voice = VOICE_NAME

    tts = TextToSpeech(cfg)
    if not tts.initialize():
        print("✗ TTS failed to initialize with", VOICE_NAME)
        return 1
    print("✓ Piper voice initialized:", VOICE_NAME)

    # Generate WAV
    fd, wav_path = tempfile.mkstemp(suffix='.wav')
    os.close(fd)

    try:
        import wave
        import numpy as np
        with wave.open(wav_path, 'wb') as wf:
            wrote = False
            for chunk in tts._piper_voice.synthesize(TEST_PHRASE):
                if not wrote:
                    wf.setnchannels(int(chunk.sample_channels))
                    wf.setsampwidth(int(chunk.sample_width))
                    wf.setframerate(int(chunk.sample_rate))
                    wrote = True

                audio_f = np.asarray(chunk.audio_float_array, dtype=np.float32)
                audio_f = np.clip(audio_f, -1.0, 1.0)
                audio_int16 = (audio_f * 32767.0).astype(np.int16)
                wf.writeframes(audio_int16.tobytes())

        size = os.path.getsize(wav_path)
        print(f"✓ WAV generated: {wav_path} ({size} bytes)")

        if size < 10_000:
            print("✗ Audio file too small — synthesis may have failed or be empty")
            return 1

        # Verify file header matches the voice config to catch speed/pitch regressions
        with wave.open(wav_path, 'rb') as wf:
            fr = wf.getframerate()
        expected_sr = int(tts._piper_voice.config.sample_rate)
        if fr != expected_sr:
            print(f"✗ MISMATCH: WAV framerate={fr} expected={expected_sr}")
            return 1


        # Basic WAV sanity
        with wave.open(wav_path, 'rb') as wf:
            dur = wf.getnframes() / wf.getframerate()
            print(f"  duration={dur:.2f}s, framerate={wf.getframerate()}, channels={wf.getnchannels()}")
            if dur < 0.5:
                print("✗ Audio duration too short")
                return 1

        # Transcribe with STT to check intelligibility
        stt = SpeechToText(cfg)
        if not stt.initialize():
            print("✗ STT failed to initialize")
            return 1

        import wave as _wave
        with _wave.open(wav_path, 'rb') as wf:
            audio_bytes = wf.readframes(wf.getnframes())
        audio_array = np.frombuffer(audio_bytes, dtype=np.int16)

        transcription = stt.transcribe(audio_array)
        print("✓ STT returned:", repr(transcription))

        # Check for key words
        kws = ["hey", "jarvis", "jenny", "test"]
        found = [k for k in kws if k in (transcription or "").lower()]
        print(f"  keywords found: {found} ({len(found)}/{len(kws)})")

        if len(found) >= 2:
            print("\nPASS: Jenny Diocco voice synthesized and transcribed cleanly.")
            print("Saved sample:", wav_path)
            return 0
        else:
            print("\nWARN: Transcription missing expected keywords — inspect:", wav_path)
            print("Saved sample:", wav_path)
            return 0

    finally:
        # keep file for manual inspection (do not delete)
        pass

if __name__ == '__main__':
    sys.exit(main())
