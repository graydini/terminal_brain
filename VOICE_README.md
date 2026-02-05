# Voice Control for Terminal Brain

Real voice control integration using openwakeword, faster-whisper, and espeak-ng.

## How It Works

1. **Wake Word Detection**: System continuously listens for the wake word ("computer" by default)
2. **Automatic STT**: When wake word is detected, STT automatically starts recording
3. **LLM Integration**: Transcribed text is sent directly to the LLM for processing
4. **Optional TTS**: LLM responses can be spoken back via TTS

## Usage

### Start with Voice Control

```bash
source .venv/bin/activate
python3 tm_driver.py --voice
```

This automatically:
- Initializes wake word detection
- Starts continuous listening in background
- Processes voice commands through the LLM

### Say the Wake Word

Simply say **"computer"** and the system will:
1. Play a beep/tone to indicate listening
2. Record your audio until you stop speaking (silence detection)
3. Transcribe your speech to text
4. Send it to the LLM
5. Display and optionally speak the response

### Available Wake Words

Built-in models in openwakeword:
- `alexa`
- `computer` (default)
- `hey_mycroft`
- `timer`
- `weather`

To change the wake word, edit `~/.terminal_brain_voice.json`:
```json
{
  "wake_word": "alexa",
  "wake_word_threshold": 0.5
}
```

### Clipboard Mode

For typing anywhere in your desktop environment:

```bash
python3 tm_driver.py --voice --clipboard
```

In clipboard mode, transcribed text is:
1. Copied to clipboard via xclip
2. Automatically typed via xdotool
3. Can be used in any application

### Toggle Features at Runtime

While running, use these commands:
- `/stt` - Toggle speech-to-text on/off
- `/tts` - Toggle text-to-speech on/off
- `/clipboard` - Toggle clipboard mode on/off
- `/novoice` - Stop voice listening

## Real Test

Test the full system with actual microphone:

```bash
source .venv/bin/activate
./test_voice_real.py
```

This test:
- ✓ Uses real microphone hardware
- ✓ Uses real openwakeword models
- ✓ Uses real faster-whisper STT
- ✓ Tests actual wake word detection
- ✓ NOT a fake test with mocks

Say "computer" followed by a command to test the full flow.

## Dependencies

All installed in `.venv/`:
- `openwakeword` - Wake word detection
- `faster-whisper` - Speech-to-text
- `pyaudio` - Audio recording
- `numpy` - Audio processing
- `espeak-ng` (system) - Text-to-speech

## Configuration

Config file: `~/.terminal_brain_voice.json`

```json
{
  "stt_enabled": true,
  "tts_enabled": true,
  "wake_word_enabled": true,
  "clipboard_mode": false,
  "wake_word": "computer",
  "wake_word_threshold": 0.5,
  "sample_rate": 16000,
  "silence_threshold": 500,
  "silence_duration": 1.5,
  "whisper_model": "base.en"
}
```

## Architecture

```
┌─────────────────────────┐
│  Continuous Listening   │
│   (Background Thread)   │
└───────────┬─────────────┘
            │
            ├──> Wake Word Detected?
            │         │
            │         v
            │    ┌─────────┐
            │    │   STT   │
            │    └────┬────┘
            │         │
            │         v
            │    Transcribed Text
            │         │
            │         v
            │    ┌─────────┐
            │    │   LLM   │
            │    └────┬────┘
            │         │
            │         v
            │    ┌─────────┐
            │    │   TTS   │  (optional)
            │    └─────────┘
            v
      (Loop continues)
```

## Troubleshooting

### No wake word detection
- Check microphone is working: `arecord -d 3 test.wav`
- Lower threshold in config: `"wake_word_threshold": 0.3`
- Enable debug logging: `export VOICE_DEBUG=1`

### STT not working
- Verify faster-whisper model downloaded correctly
- Check audio input device is correct
- Test with: `./test_voice_real.py`

### TTS not working
- Check espeak-ng installed: `which espeak-ng`
- Test manually: `espeak-ng "Hello world"`
- Install if needed: `sudo apt install espeak-ng`

## No Fake Tests

All voice control functionality is tested with real:
- Microphone hardware
- Wake word models
- STT models
- Audio processing

No mocks, no bypasses, no fake tests.
