"""Voice control module for terminal_brain.

Provides full voice control integration with:
- Wake word detection via openwakeword
- Speech-to-text via faster-whisper
- Text-to-speech via piper
- Clipboard integration for typing anywhere via xclip

All features are toggleable at runtime.
"""

import os
import sys
import time
import queue
import threading
import subprocess
import tempfile
import logging
import json
from pathlib import Path
from typing import Optional, Callable, Dict, Any
import numpy as np
import math

# Configure logging
logging.basicConfig(level=logging.DEBUG if os.environ.get('VOICE_DEBUG') else logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class VoiceConfig:
    """Configuration for voice control features."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or os.path.expanduser("~/.terminal_brain_voice.json")
        
        # Default settings
        # STT and TTS enabled by default — user expects audible responses.
        self.stt_enabled = True
        self.tts_enabled = True
        self.wake_word_enabled = True
        self.clipboard_mode = False  # When True, transcribed text goes to clipboard
        
        # Wake word settings
        # Available built-in models: alexa, hey_jarvis, hey_mycroft, timer, weather
        # Default wake word: prefer the community "computer" model (user-configurable).
        # If the community model is not present or performs poorly it will fall
        # back to the library-built-in models at runtime.
        self.wake_word = "computer"
        self.wake_word_threshold = 0.5
        
        # Audio settings
        self.sample_rate = 16000
        self.chunk_duration = 0.5  # seconds
        self.silence_threshold = 500  # RMS threshold for silence detection
        self.silence_duration = 1.5  # seconds of silence before processing
        self.max_recording_duration = 30  # max seconds to record
        
        # Model paths (will be auto-downloaded if not present)
        self.whisper_model = "base.en"  # faster-whisper model size
        self.piper_model = None  # Will use default if None
        # Default voice changed to UK English 'Jenny Diocco' (requested)
        self.piper_voice = "en_GB-jenny_dioco-medium"  # Default piper voice
        
        # Load from file if exists
        self.load()
    
    def load(self):
        """Load configuration from file."""
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r') as f:
                    data = json.load(f)
                    for key, value in data.items():
                        if hasattr(self, key):
                            setattr(self, key, value)
                logger.info(f"Loaded voice config from {self.config_path}")
            except Exception as e:
                logger.warning(f"Failed to load voice config: {e}")
    
    def save(self):
        """Save configuration to file."""
        try:
            data = {
                'stt_enabled': self.stt_enabled,
                'tts_enabled': self.tts_enabled,
                'wake_word_enabled': self.wake_word_enabled,
                'clipboard_mode': self.clipboard_mode,
                'wake_word': self.wake_word,
                'wake_word_threshold': self.wake_word_threshold,
                'sample_rate': self.sample_rate,
                'silence_threshold': self.silence_threshold,
                'silence_duration': self.silence_duration,
                'whisper_model': self.whisper_model,
                'piper_voice': self.piper_voice,
            }
            with open(self.config_path, 'w') as f:
                json.dump(data, f, indent=2)
            logger.info(f"Saved voice config to {self.config_path}")
        except Exception as e:
            logger.warning(f"Failed to save voice config: {e}")


class WakeWordDetector:
    """Wake word detection using openwakeword."""
    
    def __init__(self, config: VoiceConfig):
        self.config = config
        self.model = None
        self._initialized = False
        
    def initialize(self):
        """Initialize the wake word model."""
        if self._initialized:
            return True
            
        try:
            from openwakeword.model import Model

            # If user selected the 'computer' wake word, try to load a community
            # model (home-assistant-wakewords-collection). If not present, attempt
            # to download the common raw model filenames from the repo and load
            # them. If all of that fails, fall back to the library defaults.
            if getattr(self.config, 'wake_word', None) == 'computer':
                model_dir = Path.home() / '.local' / 'share' / 'openwakeword' / 'models' / 'computer'
                model_dir.mkdir(parents=True, exist_ok=True)

                # Discover any existing community model files (prefer deterministic order)
                found = {p.suffix.lower(): p for p in sorted(model_dir.iterdir()) if p.is_file() and p.stem.lower().startswith('computer')}

                # Prefer the exact community filenames (v2 -> v1) when attempting to download
                remote_base = (
                    'https://raw.githubusercontent.com/fwartner/'
                    'home-assistant-wakewords-collection/main/en/computer/'
                )
                preferred_remote_names = [
                    'computer_v2.onnx', 'computer_v2.tflite',
                    'computer_v1.onnx', 'computer_v1.tflite'
                ]

                # If nothing is present, attempt to download the canonical filenames
                if not found:
                    import urllib.request
                    for fname in preferred_remote_names:
                        try:
                            dst = model_dir / fname
                            # skip if already exists (race-safe)
                            if dst.exists():
                                found[dst.suffix.lower()] = dst
                                break
                            resp = urllib.request.urlopen(remote_base + fname, timeout=10)
                            if resp.status == 200:
                                with open(dst, 'wb') as f:
                                    f.write(resp.read())
                                found[dst.suffix.lower()] = dst
                                logger.info(f"Downloaded wake-word model: {dst}")
                                break
                        except Exception:
                            continue

                # Decide which artifact to use based on available runtimes
                candidate = None
                # runtime detection (prefer ONNX if available)
                onnx_ok = False
                tflite_ok = False
                try:
                    import onnxruntime as _ort  # type: ignore
                    onnx_ok = True
                except Exception:
                    onnx_ok = False
                try:
                    import tflite_runtime.interpreter as _tflite  # type: ignore
                    tflite_ok = True
                except Exception:
                    try:
                        import tensorflow as _tf  # type: ignore
                        # tensorflow contains tflite interpreter
                        tflite_ok = True
                    except Exception:
                        tflite_ok = False

                # Prefer ONNX when possible, then TFLite
                if onnx_ok and '.onnx' in found:
                    candidate = found['.onnx']
                elif tflite_ok and '.tflite' in found:
                    candidate = found['.tflite']
                elif '.onnx' in found:
                    # ONNX runtime not present but an ONNX exists — still try (openwakeword may handle)
                    candidate = found['.onnx']
                elif '.tflite' in found:
                    candidate = found['.tflite']

                # If we have a candidate, instantiate via the documented API
                if candidate is not None:
                    try:
                        logger.info(f"Attempting to load community wake-word model {candidate} (onnx_ok={onnx_ok}, tflite_ok={tflite_ok})")
                        try:
                            self.model = Model(wakeword_model_paths=[str(candidate)])
                        except TypeError:
                            # older openwakeword versions may accept a single list arg
                            self.model = Model([str(candidate)])

                        # record the custom model path for observability/tests
                        self._custom_model_path = str(candidate)
                        self._initialized = True
                        logger.info(f"Loaded wake-word model from {candidate}")
                        return True
                    except Exception as e:
                        logger.warning(f"Failed to load custom 'computer' model ({candidate}): {e}")

            # Fallback to built-in models provided by the package
            self.model = Model()  # Use defaults - loads alexa, hey_mycroft by default
            self._initialized = True
            logger.info("Wake word detector initialized")
            return True
        except ImportError:
            logger.error("openwakeword not installed. Run: pip install openwakeword")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize wake word detector: {e}")
            return False
    
    def detect(self, audio_chunk: np.ndarray) -> bool:
        """Check if wake word is detected in audio chunk.
        
        Args:
            audio_chunk: Audio data as numpy array (16-bit, 16kHz mono)
            
        Returns:
            True if wake word detected
        """
        if not self._initialized or self.model is None:
            return False
            
        try:
            # Run prediction - openwakeword expects float32 audio normalized to [-1, 1]
            if audio_chunk.dtype == np.int16:
                audio_float = audio_chunk.astype(np.float32) / 32768.0
            else:
                audio_float = audio_chunk.astype(np.float32)
            
            # Predict returns a dict with model names as keys and scores as values
            predictions = self.model.predict(audio_float)
            
            # Check any wake word exceeds threshold
            for name, score in predictions.items():
                # Score can be a float or a list depending on version
                if isinstance(score, (list, np.ndarray)):
                    max_score = max(score) if len(score) > 0 else 0
                else:
                    max_score = score
                    
                if max_score > self.config.wake_word_threshold:
                    logger.info(f"Wake word detected: {name} (score: {max_score:.3f})")
                    return True
            return False
        except Exception as e:
            logger.error(f"Wake word detection error: {e}")
            return False
    
    def reset(self):
        """Reset the wake word detector state."""
        if self.model is not None:
            try:
                self.model.reset()
            except Exception:
                pass


class SpeechToText:
    """Speech-to-text using faster-whisper."""
    
    def __init__(self, config: VoiceConfig):
        self.config = config
        self.model = None
        self._initialized = False
        
    def initialize(self):
        """Initialize the Whisper model."""
        if self._initialized:
            return True
            
        try:
            from faster_whisper import WhisperModel
            
            # Use CPU by default, GPU if available
            device = "cuda" if self._cuda_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            
            logger.info(f"Loading Whisper model '{self.config.whisper_model}' on {device}...")
            self.model = WhisperModel(
                self.config.whisper_model,
                device=device,
                compute_type=compute_type
            )
            self._initialized = True
            logger.info("Speech-to-text initialized")
            return True
        except ImportError:
            logger.error("faster-whisper not installed. Run: pip install faster-whisper")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize STT: {e}")
            return False
    
    def _cuda_available(self) -> bool:
        """Check if CUDA is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe audio to text.
        
        Args:
            audio: Audio data as numpy array (float32, 16kHz mono)
            
        Returns:
            Transcribed text
        """
        if not self._initialized or self.model is None:
            return ""
            
        try:
            # Ensure audio is float32 and normalized
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            
            segments, info = self.model.transcribe(
                audio,
                beam_size=5,
                language="en",
                vad_filter=True,
                vad_parameters=dict(
                    min_silence_duration_ms=500,
                    speech_pad_ms=200
                )
            )
            
            text = " ".join([segment.text.strip() for segment in segments])
            logger.info(f"Transcribed: {text}")
            return text
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""
    
    def transcribe_file(self, audio_path: str) -> str:
        """Transcribe audio from file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Transcribed text
        """
        if not self._initialized or self.model is None:
            return ""
            
        try:
            segments, info = self.model.transcribe(
                audio_path,
                beam_size=5,
                language="en",
                vad_filter=True
            )
            
            text = " ".join([segment.text.strip() for segment in segments])
            return text
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return ""


class TextToSpeech:
    """Text-to-speech using piper."""
    
    def __init__(self, config: VoiceConfig):
        self.config = config
        self._initialized = False
        self._init_attempted = False
        self._piper_path = None
        self._voice_path = None
        self._piper_voice = None  # piper.voice.PiperVoice instance
        self._use_espeak = False
        
    def initialize(self):
        """Initialize TTS engine using piper."""
        # Record that initialization was attempted so caller/UI can distinguish
        # "not yet attempted" from "attempted and failed" (avoids false warnings).
        self._init_attempted = True
        if self._initialized:
            return True
            
        try:
            # Use piper TTS as instructed - no fallbacks allowed
            try:
                from piper import PiperVoice
                
                # Download voice if needed
                model_path, config_path = self._download_voice_model()
                if model_path and config_path:
                    self._piper_voice = PiperVoice.load(model_path, config_path=config_path)
                    self._initialized = True
                    logger.info(f"Text-to-speech initialized with piper voice: {self.config.piper_voice}")
                    return True
                else:
                    logger.error(f"Failed to download piper voice model: {self.config.piper_voice}")
                    return False
            except ImportError:
                logger.error("piper-tts package not installed. Run: pip install piper-tts")
                return False
            except Exception as e:
                logger.error(f"piper initialization error: {e}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to initialize TTS: {e}")
            return False
    
    def _download_voice_model(self):
        """Download piper voice model from HuggingFace."""
        try:
            voice_name = self.config.piper_voice
            voice_dir = Path.home() / ".local" / "share" / "piper" / "voices"
            voice_dir.mkdir(parents=True, exist_ok=True)
            
            model_path = voice_dir / f"{voice_name}.onnx"
            config_path = voice_dir / f"{voice_name}.onnx.json"
            
            # Check if already downloaded
            if model_path.exists() and config_path.exists():
                if model_path.stat().st_size > 1000 and config_path.stat().st_size > 100:
                    logger.info(f"Using cached voice model: {voice_name}")
                    return str(model_path), str(config_path)
            
            # Download from HuggingFace
            logger.info(f"Downloading piper voice: {voice_name}")
            base_url = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
            
            # Parse voice name: en_US-lessac-medium
            parts = voice_name.split('-')
            if len(parts) >= 2:
                lang_country = parts[0]  # en_US
                speaker = parts[1]        # lessac
                quality = parts[2] if len(parts) > 2 else "medium"
                
                lang = lang_country.split('_')[0]  # en
                
                model_url = f"{base_url}/{lang}/{lang_country}/{speaker}/{quality}/{voice_name}.onnx"
                config_url = f"{base_url}/{lang}/{lang_country}/{speaker}/{quality}/{voice_name}.onnx.json"
                
                # Download files
                subprocess.run(['curl', '-L', '-o', str(model_path), model_url], 
                             check=True, capture_output=True)
                subprocess.run(['curl', '-L', '-o', str(config_path), config_url], 
                             check=True, capture_output=True)
                
                if model_path.exists() and config_path.exists():
                    logger.info(f"Downloaded voice model: {voice_name}")
                    return str(model_path), str(config_path)
            
            logger.error(f"Failed to download voice: {voice_name}")
            return None, None
            
        except Exception as e:
            logger.error(f"Voice download error: {e}")
            return None, None
    
    def _ensure_voice_model(self):
        """Ensure voice model is downloaded (legacy method for CLI)."""
        voice_dir = Path.home() / ".local" / "share" / "piper" / "voices"
        voice_dir.mkdir(parents=True, exist_ok=True)
        
        voice_name = self.config.piper_voice
        voice_file = voice_dir / f"{voice_name}.onnx"
        
        if voice_file.exists() and voice_file.stat().st_size > 1000:
            self._voice_path = str(voice_file)
            return
            
        # Try to download the voice
        try:
            logger.info(f"Downloading voice model: {voice_name}")
            base_url = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
            
            # Parse voice name to get path
            parts = voice_name.split('-')
            if len(parts) >= 3:
                lang = parts[0]
                speaker = parts[1]
                quality = parts[2]
                
                model_url = f"{base_url}/{lang}/{lang}_{speaker}/{quality}/{voice_name}.onnx"
                config_url = f"{base_url}/{lang}/{lang}_{speaker}/{quality}/{voice_name}.onnx.json"
                
                # Download files
                subprocess.run([
                    'curl', '-L', '-o', str(voice_file), model_url
                ], check=True)
                subprocess.run([
                    'curl', '-L', '-o', str(voice_file) + ".json", config_url
                ], check=True)
                
                self._voice_path = str(voice_file)
                logger.info(f"Downloaded voice model to {voice_file}")
        except Exception as e:
            logger.warning(f"Failed to download voice model: {e}")
            self._voice_path = None
    
    def speak(self, text: str, blocking: bool = True) -> bool:
        """Speak text using piper TTS without creating temp files or printing paths.

        Workflow:
        - Consume Piper AudioChunk iterator into a single numpy array.
        - Resample to the configured sample rate if necessary (lightweight numpy interp).
        - Play in-memory using PyAudio if available; otherwise stream a WAV to aplay via stdin.

        Returns True on successful playback, False otherwise. No user-visible
        console prints are emitted — only logging is used for diagnostics.
        """
        if not self._initialized:
            logger.error("TTS not initialized")
            return False
        if not text.strip():
            logger.warning("Empty text provided to speak()")
            return False

        # Collect chunks
        try:
            import numpy as _np, io, wave as _wave
            frames = []
            src_sr = None
            chans = 1
            sw = 2

            for chunk in self._piper_voice.synthesize(text):
                try:
                    audio_f = _np.asarray(chunk.audio_float_array, dtype=_np.float32)
                except Exception:
                    audio_f = _np.asarray(getattr(chunk, 'audio', []), dtype=_np.float32)
                frames.append(audio_f)
                if src_sr is None:
                    src_sr = int(getattr(chunk, 'sample_rate', getattr(chunk, 'sampleRate', self.config.sample_rate)))
                    chans = int(getattr(chunk, 'sample_channels', 1))
                    sw = int(getattr(chunk, 'sample_width', 2))

            if not frames:
                logger.error('Piper returned no audio chunks')
                return False

            audio = _np.concatenate(frames)
            audio = _np.clip(audio, -1.0, 1.0)

            target_sr = int(self.config.sample_rate)
            if src_sr != target_sr:
                # Lightweight resample using interpolation (sufficient for TTS playback)
                try:
                    src_t = _np.linspace(0, len(audio) / src_sr, num=len(audio), endpoint=False)
                    tgt_len = int(round(len(audio) * (target_sr / src_sr)))
                    tgt_t = _np.linspace(0, len(audio) / src_sr, num=tgt_len, endpoint=False)
                    audio = _np.interp(tgt_t, src_t, audio).astype(_np.float32)
                    logger.debug(f'Resampled TTS audio {src_sr}->{target_sr} ({len(frames)} chunks)')
                except Exception as e:
                    logger.exception('Resample failed; proceeding with source rate')
                    target_sr = src_sr

            # Convert to 16-bit PCM
            pcm = (audio * 32767.0).astype(_np.int16).tobytes()

            # Try in-process playback via PyAudio first (preferred, no temp files)
            try:
                import pyaudio as _pya
                p = _pya.PyAudio()
                fmt = _pya.paInt16
                stream = p.open(format=fmt, channels=chans, rate=target_sr, output=True)
                stream.write(pcm)
                stream.stop_stream()
                stream.close()
                p.terminate()
                logger.info('TTS playback completed (in-process)')
                return True
            except Exception as e:
                logger.debug(f'In-process playback unavailable: {e}')

            # Fallback: write WAV to an in-memory buffer and pipe to aplay via stdin
            try:
                bio = io.BytesIO()
                with _wave.open(bio, 'wb') as wf:
                    wf.setnchannels(chans)
                    wf.setsampwidth(2)
                    wf.setframerate(target_sr)
                    wf.writeframes(pcm)
                bio.seek(0)

                # Stream to aplay via stdin (avoid temp file). Do not print command or path.
                proc = subprocess.Popen(['aplay', '-q', '-f', 'S16_LE', '-r', str(target_sr)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                proc.stdin.write(bio.read())
                proc.stdin.close()
                if blocking:
                    proc.wait(timeout=10)
                logger.info('TTS playback completed (aplay pipe)')
                return proc.returncode == 0 or proc.returncode is None
            except FileNotFoundError:
                logger.error('No available audio playback method (PyAudio and aplay missing)')
                return False
            except Exception as e:
                logger.exception(f'Failed to play TTS via pipe: {e}')
                return False

        except Exception as e:
            logger.exception(f'TTS speak error: {e}')
            return False
    
    def _play_audio(self, wav_path: str, blocking: bool = True) -> bool:
        """Play a WAV file. Returns True on success, False on failure.

        Strategy:
        - Prefer system players (paplay/aplay).
        - If none are available, attempt in-process playback via PyAudio (not a TTS fallback).
        - Do not call any other TTS engines.
        """
        try:
            logger.debug(f"Playing audio (file): {wav_path}")
            # Try paplay first (PulseAudio)
            result = subprocess.run(['which', 'paplay'], capture_output=True)
            if result.returncode == 0:
                cmd = ['paplay', wav_path]
            else:
                # Fall back to aplay (ALSA) if present
                result = subprocess.run(['which', 'aplay'], capture_output=True)
                if result.returncode == 0:
                    cmd = ['aplay', '-q', wav_path]
                else:
                    cmd = None

            if cmd:
                try:
                    if blocking:
                        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return True
                except Exception as e:
                    logger.warning(f"System player failed: {e}")

            # If no system player or it failed, try in-process playback via PyAudio
            try:
                import wave, pyaudio
                wf = wave.open(wav_path, 'rb')
                p = pyaudio.PyAudio()
                stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                                channels=wf.getnchannels(),
                                rate=wf.getframerate(),
                                output=True)

                data = wf.readframes(1024)
                while data:
                    stream.write(data)
                    data = wf.readframes(1024)

                stream.stop_stream()
                stream.close()
                p.terminate()
                return True
            except Exception as e:
                logger.error(f"In-process playback failed: {e}")
                return False

        except Exception as e:
            logger.error(f"Audio playback error: {e}")
            return False

    def playback_check(self) -> bool:
        """Lightweight playback check used at startup to detect broken audio stacks.

        - Writes a short silent WAV using configured sample rate and attempts
          to play it via the standard playback path.
        - Returns True if playback appears functional, False otherwise.
        """
        """In-memory playback check (no temp files).

        Create a very short silent buffer, write it to an in-memory WAV and
        attempt playback using the same in-memory path used by speak().
        """
        import wave
        import numpy as _np, io

        sr = int(getattr(self, '_piper_voice', None).config.sample_rate) if getattr(self, '_piper_voice', None) and getattr(self._piper_voice, 'config', None) else int(self.config.sample_rate)
        duration = 0.05
        frames = int(sr * duration)
        silent = (_np.zeros(frames, dtype=_np.int16)).tobytes()

        try:
            bio = io.BytesIO()
            with wave.open(bio, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(silent)
            bio.seek(0)

            # Try in-process playback first
            try:
                import pyaudio
                wf = wave.open(bio, 'rb')
                p = pyaudio.PyAudio()
                stream = p.open(format=p.get_format_from_width(wf.getsampwidth()),
                                channels=wf.getnchannels(),
                                rate=wf.getframerate(),
                                output=True)
                data = wf.readframes(1024)
                while data:
                    stream.write(data)
                    data = wf.readframes(1024)
                stream.stop_stream(); stream.close(); p.terminate()
                return True
            except Exception:
                # Fallback to piping to aplay (no temp file)
                try:
                    proc = subprocess.Popen(['aplay', '-q', '-f', 'S16_LE', '-r', str(sr)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    proc.stdin.write(bio.getvalue())
                    proc.stdin.close()
                    proc.wait(timeout=5)
                    return proc.returncode == 0
                except Exception:
                    return False
        except Exception as e:
            logger.exception(f"playback_check failed: {e}")
            return False
    
    def speak_async(self, text: str):
        """Speak text asynchronously."""
        thread = threading.Thread(target=self.speak, args=(text, True), daemon=True)
        thread.start()


class ClipboardManager:
    """Manage clipboard integration for typing anywhere."""
    
    def __init__(self):
        self._tool = None
        self._initialize()
    
    def _initialize(self):
        """Find available clipboard tool."""
        for tool in ['xclip', 'xsel', 'wl-copy']:
            try:
                result = subprocess.run(['which', tool], capture_output=True)
                if result.returncode == 0:
                    self._tool = tool
                    logger.info(f"Using clipboard tool: {tool}")
                    return
            except Exception:
                pass
        logger.warning("No clipboard tool found. Install xclip or xsel.")
    
    def copy(self, text: str) -> bool:
        """Copy text to clipboard.
        
        Args:
            text: Text to copy
            
        Returns:
            True if successful
        """
        if not self._tool:
            return False
            
        try:
            if self._tool == 'xclip':
                cmd = ['xclip', '-selection', 'clipboard']
            elif self._tool == 'xsel':
                cmd = ['xsel', '--clipboard', '--input']
            elif self._tool == 'wl-copy':
                cmd = ['wl-copy']
            else:
                return False
                
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            proc.communicate(input=text.encode('utf-8'))
            return proc.returncode == 0
        except Exception as e:
            logger.error(f"Clipboard copy error: {e}")
            return False
    
    def paste(self) -> str:
        """Get text from clipboard.
        
        Returns:
            Clipboard contents
        """
        if not self._tool:
            return ""
            
        try:
            if self._tool == 'xclip':
                cmd = ['xclip', '-selection', 'clipboard', '-o']
            elif self._tool == 'xsel':
                cmd = ['xsel', '--clipboard', '--output']
            elif self._tool == 'wl-copy':
                cmd = ['wl-paste']
            else:
                return ""
                
            result = subprocess.run(cmd, capture_output=True, text=True)
            return result.stdout if result.returncode == 0 else ""
        except Exception as e:
            logger.error(f"Clipboard paste error: {e}")
            return ""
    
    def type_text(self, text: str) -> bool:
        """Type text at cursor position using xdotool.
        
        Args:
            text: Text to type
            
        Returns:
            True if successful
        """
        try:
            # First copy to clipboard, then use xdotool to paste
            if self.copy(text):
                # Use xdotool to paste (Ctrl+V)
                subprocess.run(['xdotool', 'key', 'ctrl+v'], check=True)
                return True
            return False
        except Exception as e:
            logger.error(f"Type text error: {e}")
            return False


class AudioRecorder:
    """Record audio from microphone."""
    
    def __init__(self, config: VoiceConfig):
        self.config = config
        self._stream = None
        self._audio = None
        self._initialized = False
        
    def initialize(self):
        """Initialize audio recording."""
        if self._initialized:
            return True
            
        try:
            import pyaudio
            self._audio = pyaudio.PyAudio()
            self._initialized = True
            logger.info("Audio recorder initialized")
            return True
        except ImportError:
            logger.error("pyaudio not installed. Run: pip install pyaudio")
            return False
        except Exception as e:
            logger.error(f"Failed to initialize audio: {e}")
            return False
    
    def record_until_silence(self, 
                            on_audio_chunk: Optional[Callable[[np.ndarray], None]] = None,
                            stop_event: Optional[threading.Event] = None,
                            mode_event: Optional[threading.Event] = None) -> np.ndarray:
        """Record audio until silence is detected.

        Args:
            on_audio_chunk: Callback for each audio chunk (for wake word detection)
            stop_event: Event to signal recording should stop
            mode_event: Event indicating listen-mode changed (break early)

        Returns:
            Recorded audio as numpy array
        """
        if not self._initialized or self._audio is None:
            return np.array([], dtype=np.int16)

        import pyaudio

        chunk_size = int(self.config.sample_rate * self.config.chunk_duration)
        frames = []
        silence_frames = 0
        max_silence_frames = int(self.config.silence_duration / self.config.chunk_duration)
        max_frames = int(self.config.max_recording_duration / self.config.chunk_duration)

        try:
            stream = self._audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.config.sample_rate,
                input=True,
                frames_per_buffer=chunk_size
            )

            logger.info("Recording started...")

            while len(frames) < max_frames:
                # Global stop requested
                if stop_event and stop_event.is_set():
                    break
                # Mode change requested (switch to/from STT/wake-word)
                if mode_event and mode_event.is_set():
                    logger.debug("Mode change event set — aborting current recording")
                    break

                data = stream.read(chunk_size, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16)

                # Call chunk callback if provided
                if on_audio_chunk:
                    on_audio_chunk(audio_chunk)

                frames.append(audio_chunk)

                # Check for silence
                rms = np.sqrt(np.mean(audio_chunk.astype(np.float32) ** 2))
                if rms < self.config.silence_threshold:
                    silence_frames += 1
                    if silence_frames >= max_silence_frames:
                        logger.info("Silence detected, stopping recording")
                        break
                else:
                    silence_frames = 0

            stream.stop_stream()
            stream.close()

        except Exception as e:
            logger.error(f"Recording error: {e}")
            return np.array([], dtype=np.int16)

        if frames:
            return np.concatenate(frames)
        return np.array([], dtype=np.int16)
    
    def cleanup(self):
        """Clean up audio resources."""
        if self._audio:
            try:
                self._audio.terminate()
            except Exception:
                pass
            self._audio = None
        self._initialized = False


class AudioLevelMeter:
    """Terminal audio-level meter (lightweight, no external deps).

    - Renders a live bar + spinner from RMS values
    - Disabled when stdout is not a TTY
    - Throttles updates to avoid flooding the terminal
    """

    SPINNER = "|/-\\"

    def __init__(self, width: int = 20, min_db: float = -50.0, max_db: float = -5.0):
        self.width = width
        self.min_db = min_db
        self.max_db = max_db
        self._spinner_i = 0
        self._last_print = 0.0
        self._throttle = 1 / 20.0  # 20 Hz
        self._is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        self._visible = False

    @staticmethod
    def _rms_to_db(rms: float) -> float:
        if rms <= 0:
            return -999.0
        return 20.0 * math.log10(rms)

    def update(self, rms: float):
        """Update meter with RMS (float)."""
        if not self._is_tty or getattr(self, '_suspended', False) or not getattr(self, '_enabled', True):
            return
        now = time.time()
        if now - self._last_print < self._throttle:
            return
        self._last_print = now

        db = self._rms_to_db(rms)
        norm = 0.0
        if db > self.min_db:
            norm = (db - self.min_db) / max(1e-6, (self.max_db - self.min_db))
            norm = max(0.0, min(1.0, norm))

        bars = int(round(norm * self.width))
        spacer = self.width - bars
        spinner = self.SPINNER[self._spinner_i % len(self.SPINNER)]
        self._spinner_i += 1

        line = f"\r🔊 [{'#'*bars}{' ' * spacer}] {spinner} {db:5.1f} dB"
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
            self._visible = True
        except Exception:
            self._visible = False

    def suspend(self):
        """Temporarily stop rendering the meter (used while prompting)."""
        self._suspended = True

    def resume(self):
        """Resume rendering the meter after a suspend()."""
        self._suspended = False

    def set_enabled(self, enabled: bool):
        """Persistently enable/disable the meter (configurable)."""
        self._enabled = bool(enabled)
        if not self._enabled:
            self.clear()

    def pulse(self):
        """Visual pulse when wake word detected."""
        if not self._is_tty:
            return
        try:
            sys.stdout.write("\r🎯 WAKE WORD DETECTED!                     \n")
            sys.stdout.flush()
            self._visible = False
        except Exception:
            pass

    def clear(self):
        if not self._is_tty:
            return
        if self._visible:
            try:
                sys.stdout.write("\r" + " " * (self.width + 40) + "\r")
                sys.stdout.flush()
                self._visible = False
            except Exception:
                pass


class VoiceController:
    """Main voice control orchestrator.
    
    Integrates wake word detection, STT, TTS, and clipboard functionality.
    """
    
    def __init__(self, config: Optional[VoiceConfig] = None):
        self.config = config or VoiceConfig()
        
        # Components
        self.wake_word = WakeWordDetector(self.config)
        self.stt = SpeechToText(self.config)
        self.tts = TextToSpeech(self.config)
        self.clipboard = ClipboardManager()
        self.recorder = AudioRecorder(self.config)
        
        # State
        self._running = False
        self._stop_event = threading.Event()
        # Event set when a listen-mode change occurs (wake-word <-> STT-only)
        self._mode_change_event = threading.Event()
        self._listen_thread = None
        self._command_callback: Optional[Callable[[str], Optional[str]]] = None
        
        # Audio processing queue
        self._audio_queue = queue.Queue()

        # Terminal audio level indicator (animated) — shows live RMS while listening
        self._level_meter = AudioLevelMeter()
        # Session-scoped set to ensure user-facing warnings are printed at most once per run
        self._session_warnings = set()

    def _warn_once(self, key: str, message: str):
        """Print a user-facing warning exactly once per session for the given key."""
        try:
            if key in self._session_warnings:
                return
            print(message, flush=True)
            self._session_warnings.add(key)
        except Exception:
            # Never raise from a UI helper
            pass
        
    def initialize(self) -> bool:
        """Initialize all voice components.
        
        Returns:
            True if all required components initialized successfully
        """
        success = True
        
        if not self.recorder.initialize():
            logger.error("Failed to initialize audio recorder")
            success = False
        
        if self.config.wake_word_enabled:
            if not self.wake_word.initialize():
                logger.warning("Wake word detection disabled")
                self.config.wake_word_enabled = False
        
        if self.config.stt_enabled:
            if not self.stt.initialize():
                logger.warning("Speech-to-text disabled")
                self.config.stt_enabled = False
        
        if self.config.tts_enabled:
            if not self.tts.initialize():
                logger.warning("Text-to-speech disabled")
                self.config.tts_enabled = False
            else:
                # Perform a lightweight playback self-check; if playback fails
                # the system is in a broken audio state (Piper may be present
                # but system playback is unusable). In that case, auto-disable
                # TTS to avoid "enabled but silently broken" behavior and
                # persist the change so the user isn't misled by the UI.
                try:
                    ok = self.tts.playback_check()
                    if not ok:
                        logger.warning("TTS playback check failed — disabling TTS to avoid misleading UI")
                        self.config.tts_enabled = False
                        try:
                            self.config.save()
                        except Exception:
                            pass
                        print("\n\033[1;31m[TTS] Playback unavailable — TTS has been disabled. Run '/tts' to re-enable after fixing audio.\033[0m", flush=True)
                except Exception:
                    # Non-fatal: if the check itself errors, leave the configured state
                    logger.exception('TTS playback_check raised an exception')
        
        return success
    
    def set_command_callback(self, callback: Callable[[str], Optional[str]]):
        """Set callback for processing voice commands.
        
        The callback receives the transcribed text and should return
        an optional response to speak.
        """
        self._command_callback = callback
    
    def toggle_stt(self, enabled: Optional[bool] = None):
        """Toggle speech-to-text on/off.

        When STT is *manually* enabled we enter a direct STT-only mode that
        bypasses wake-word detection (hot-mic / transcribe-anything). When
        STT is turned off we restore the previous wake-word setting.
        """
        # Determine new STT state
        if enabled is None:
            new_state = not self.config.stt_enabled
        else:
            new_state = bool(enabled)

        # If enabling STT manually: remember previous wake-word state and
        # disable wake-word detection so the system transcribes immediately.
        if new_state and not self.config.stt_enabled:
            self._prev_wake_word_enabled = getattr(self, '_prev_wake_word_enabled', None)
            self._prev_wake_word_enabled = self.config.wake_word_enabled
            self.config.wake_word_enabled = False

            # Lower silence threshold temporarily for STT-only mode so quieter
            # human speech is captured reliably.
            self._prev_silence_threshold = getattr(self, '_prev_silence_threshold', None)
            try:
                self._prev_silence_threshold = int(self.config.silence_threshold)
            except Exception:
                self._prev_silence_threshold = None
            self.config.silence_threshold = min(300, int(self.config.silence_threshold))

            self.config.stt_enabled = True
            logger.info("STT enabled (STT-only mode). Wake-word detection temporarily disabled.")

            # If listener is running, notify it to switch modes promptly
            if getattr(self, '_running', False):
                try:
                    self._mode_change_event.set()
                except Exception:
                    pass

        # If disabling STT: restore previous wake-word setting if we changed it
        elif not new_state and self.config.stt_enabled:
            self.config.stt_enabled = False

            # restore previous silence threshold
            if getattr(self, '_prev_silence_threshold', None) is not None:
                try:
                    self.config.silence_threshold = int(self._prev_silence_threshold)
                except Exception:
                    pass
                self._prev_silence_threshold = None

            if getattr(self, '_prev_wake_word_enabled', None) is not None:
                self.config.wake_word_enabled = self._prev_wake_word_enabled
                self._prev_wake_word_enabled = None
                logger.info("STT disabled. Restored wake-word detection state.")
            else:
                logger.info("STT disabled.")

            # notify running listener to re-evaluate mode
            if getattr(self, '_running', False):
                try:
                    self._mode_change_event.set()
                except Exception:
                    pass

        else:
            # No-op (state unchanged)
            logger.info(f"STT {'enabled' if self.config.stt_enabled else 'disabled'} (no change)")

        self.config.save()
        
    def toggle_tts(self, enabled: Optional[bool] = None):
        """Toggle text-to-speech on/off."""
        if enabled is None:
            self.config.tts_enabled = not self.config.tts_enabled
        else:
            self.config.tts_enabled = enabled
        logger.info(f"TTS {'enabled' if self.config.tts_enabled else 'disabled'}")
        self.config.save()
    
    def toggle_clipboard_mode(self, enabled: Optional[bool] = None):
        """Toggle clipboard mode (type anywhere)."""
        if enabled is None:
            self.config.clipboard_mode = not self.config.clipboard_mode
        else:
            self.config.clipboard_mode = enabled
        logger.info(f"Clipboard mode {'enabled' if self.config.clipboard_mode else 'disabled'}")
        self.config.save()
    
    def listen_once(self) -> str:
        """Record and transcribe a single utterance.
        
        Returns:
            Transcribed text
        """
        if not self.config.stt_enabled:
            return ""
        
        # Play a beep to indicate listening (optional)
        self._play_listening_indicator()
        
        # Record audio
        audio = self.recorder.record_until_silence(stop_event=self._stop_event)
        
        if len(audio) == 0:
            return ""
        
        # Transcribe
        text = self.stt.transcribe(audio)
        
        # Handle result
        if text:
            if self.config.clipboard_mode:
                # Copy to clipboard and type
                self.clipboard.type_text(text)
            else:
                # Process as command
                if self._command_callback:
                    response = self._command_callback(text)
                    if response and self.config.tts_enabled:
                        self.tts.speak(response)
        
        return text
    
    def listen_continuous(self):
        """Start continuous listening with wake word detection."""
        if self._running:
            logger.warning("Already listening")
            return
            
        self._running = True
        self._stop_event.clear()
        
        self._listen_thread = threading.Thread(target=self._continuous_listen_loop, daemon=True)
        self._listen_thread.start()
        logger.info("Continuous listening started")
    
    def _continuous_listen_loop(self):
        """Background thread for continuous listening."""
        import pyaudio
        
        chunk_size = int(self.config.sample_rate * self.config.chunk_duration)
        
        try:
            audio = self.recorder._audio
            if audio is None:
                return
                
            stream = audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.config.sample_rate,
                input=True,
                frames_per_buffer=chunk_size
            )
            
            # Mode selection: wake-word vs continuous STT
            if self.config.stt_enabled and not self.config.wake_word_enabled:
                logger.info("Continuous STT-only mode (bypassing wake-word)")
                print(f"\n🎤 Continuous STT active — transcribing (say anything)...", flush=True)

                while self._running and not self._stop_event.is_set():
                    try:
                        # Record a single utterance and transcribe immediately
                        # Record one utterance; allow mode changes to interrupt
                        audio = self.recorder.record_until_silence(stop_event=self._stop_event,
                                                                   mode_event=self._mode_change_event)
                        # If a mode change happened, break to outer loop so mode is re-evaluated
                        if self._mode_change_event.is_set():
                            self._mode_change_event.clear()
                            break

                        if audio is None or len(audio) == 0:
                            continue

                        try:
                            # update level meter with last chunk RMS for feedback
                            rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
                        except Exception:
                            rms = 0.0
                        try:
                            self._level_meter.update(rms)
                        except Exception:
                            pass

                        # Transcribe and handle as a command immediately
                        text = self.stt.transcribe(audio)
                        # Only print "no speech" once per recorded utterance to avoid spam
                        if text:
                            print(f"📝 Transcribed: '{text}'", flush=True)
                            self._handle_voice_command(text)
                        else:
                            # Use a short-lived local guard so repeated empty transcriptions
                            # during the same recorded utterance don't spam the terminal.
                            if not getattr(self, '_last_utterance_no_speech', False):
                                print("⚠ No speech detected", flush=True)
                                self._last_utterance_no_speech = True

                        # Reset the per-utterance guard before the next record loop iteration
                        try:
                            if self._mode_change_event.is_set():
                                self._last_utterance_no_speech = False
                        except Exception:
                            self._last_utterance_no_speech = False

                        continue
                    except Exception as e:
                        logger.error(f"STT-only listen loop error: {e}")
                        time.sleep(0.1)

            # Default: wake-word driven listening
            logger.info("Listening for wake word...")
            wk = getattr(self.config, 'wake_word', None)
            if wk:
                print(f"\n🎤 Listening for wake word (say '{wk}')...", flush=True)
            else:
                print("\n🎤 Listening for wake word...", flush=True)

            while self._running and not self._stop_event.is_set():
                try:
                    data = stream.read(chunk_size, exception_on_overflow=False)
                    audio_chunk = np.frombuffer(data, dtype=np.int16)
                    
                    # Update visual audio-level meter (proof we're listening)
                    try:
                        rms = float(np.sqrt(np.mean(audio_chunk.astype(np.float32) ** 2)))
                    except Exception:
                        rms = 0.0
                    try:
                        self._level_meter.update(rms)
                    except Exception:
                        pass

                    # Check for wake word
                    if self.config.wake_word_enabled and self.wake_word.detect(audio_chunk):
                        # delegate to helper so other code paths (self-wake) can reuse behavior
                        try:
                            self._on_wakeword_detected()
                        except Exception as e:
                            logger.error(f"Error handling wake word: {e}")                                
                except Exception as e:
                    logger.error(f"Listen loop error: {e}")
                    time.sleep(0.1)
                    
            stream.stop_stream()
            stream.close()
            
        except Exception as e:
            logger.error(f"Continuous listen error: {e}")
        finally:
            self._running = False
    
    def _on_wakeword_detected(self):
        """Shared handling for a detected wake word (visuals + record + process)."""
        logger.info("Wake word detected!")
        try:
            self._level_meter.pulse()
        except Exception:
            pass
        print("\n✓ Wake word detected! Listening for command...", flush=True)
        self._play_listening_indicator()
        try:
            self.wake_word.reset()
        except Exception:
            pass

        # Record and process command
        print("🎙️  Recording...", flush=True)

        # Pass mode-change event so recording can be interrupted
        command_audio = self.recorder.record_until_silence(
            stop_event=self._stop_event,
            mode_event=self._mode_change_event,
        )

        if len(command_audio) > 0:
            print("✓ Processing command...", flush=True)
            text = self.stt.transcribe(command_audio)
            if text:
                print(f"📝 Transcribed: '{text}'", flush=True)
                self._handle_voice_command(text)
            else:
                # Deduplicate this user-facing warning so it doesn't spam the UI
                self._warn_once('wake_no_speech', "⚠ No speech detected")
        else:
            # Record-level condition — print once per session to avoid flooding
            self._warn_once('wake_no_audio', "⚠ No audio recorded")

        wk = getattr(self.config, 'wake_word', None)
        if wk:
            # Always show the configured wake word to the user (do not hard-code)
            print(f"\n🎤 Listening for wake word (say '{wk}')...", flush=True)

    def self_wake_via_tts(self, text: str, record_seconds: float = 2.0, stt_confidence: float = 0.5) -> bool:
        """Play `text` via TTS, record the microphone, and if STT confirms the
        same wake word was heard, trigger the wake-word handling path.

        Returns True if the self-wake path triggered.
        """
        if not self._running:
            logger.debug("self_wake_via_tts called while listener not running")

        # Only consider candidate if the spoken text contains the configured wake word
        wk = getattr(self.config, 'wake_word', None)
        if not wk:
            return False
        if wk.lower() not in text.lower():
            return False

        # Play via TTS (blocking) and immediately record what the mic picks up
        try:
            self.tts.speak(text, blocking=True)
        except Exception as e:
            logger.error(f"self_wake: TTS playback failed: {e}")
            return False

        # Record a fixed short capture via arecord to reliably capture playback
        import tempfile, subprocess
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tf:
            tmp_path = tf.name
        try:
            # Start recording slightly before playback to reliably capture speaker->mic
            cmd = ['arecord', '-d', str(max(1, int(record_seconds))), '-f', 'S16_LE', '-r', str(self.config.sample_rate), tmp_path]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # small pause to ensure recorder is primed
            import time as _time; _time.sleep(0.05)
            # Playback (blocking)
            self.tts.speak(text, blocking=True)
            proc.wait()

            # Use STT to verify the wake word was actually captured
            text_out = self.stt.transcribe_file(tmp_path)
            if not text_out:
                logger.info("self_wake: STT returned empty transcription")
                return False
            logger.info(f"self_wake: STT heard: {text_out}")
            if wk.lower() in text_out.lower():
                # Trigger the same handling as a real wake word
                self._on_wakeword_detected()
                return True
            return False
        except Exception as e:
            logger.error(f"self_wake: capture/STT failed: {e}")
            return False
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    def _handle_voice_command(self, text: str):
        """Handle a recognized voice command."""
        logger.info(f"Voice command: {text}")
        
        # Check for built-in commands
        text_lower = text.lower().strip()
        
        if any(phrase in text_lower for phrase in ['stop listening', 'stop voice', 'be quiet']):
            self.stop()
            if self.config.tts_enabled:
                self.tts.speak("Voice control stopped")
            return
            
        if any(phrase in text_lower for phrase in ['enable clipboard', 'clipboard mode', 'type mode']):
            self.toggle_clipboard_mode(True)
            if self.config.tts_enabled:
                self.tts.speak("Clipboard mode enabled")
            return
            
        if any(phrase in text_lower for phrase in ['disable clipboard', 'command mode']):
            self.toggle_clipboard_mode(False)
            if self.config.tts_enabled:
                self.tts.speak("Command mode enabled")
            return
            
        if any(phrase in text_lower for phrase in ['mute', 'disable speech', 'be silent']):
            self.toggle_tts(False)
            return
            
        if any(phrase in text_lower for phrase in ['unmute', 'enable speech', 'speak']):
            self.toggle_tts(True)
            self.tts.speak("Speech enabled")
            return
        
        # Handle based on mode
        if self.config.clipboard_mode:
            # Type the text at cursor
            self.clipboard.type_text(text)
        else:
            # Process as command
            if self._command_callback:
                response = self._command_callback(text)
                if response and self.config.tts_enabled:
                    self.tts.speak(response)
    
    def _play_listening_indicator(self):
        """Play a sound to indicate we're listening."""
        try:
            # Try to play a simple beep
            subprocess.run(
                ['paplay', '/usr/share/sounds/freedesktop/stereo/message.oga'],
                capture_output=True,
                timeout=1
            )
        except Exception:
            # Fallback: use console bell
            sys.stdout.write('\a')
            sys.stdout.flush()
    
    def stop(self):
        """Stop listening."""
        self._running = False
        self._stop_event.set()
        
        if self._listen_thread and self._listen_thread.is_alive():
            self._listen_thread.join(timeout=2)
        
        logger.info("Voice control stopped")
    
    def cleanup(self):
        """Clean up all resources."""
        self.stop()
        self.recorder.cleanup()
        self.config.save()


# Convenience functions for direct use
_controller: Optional[VoiceController] = None


def get_voice_controller() -> VoiceController:
    """Get or create the global voice controller."""
    global _controller
    if _controller is None:
        _controller = VoiceController()
    return _controller


def listen() -> str:
    """Record and transcribe a single utterance."""
    controller = get_voice_controller()
    if not controller._running:
        controller.initialize()
    return controller.listen_once()


def speak(text: str, blocking: bool = True):
    """Speak text using TTS."""
    controller = get_voice_controller()
    if not controller.tts._initialized:
        controller.tts.initialize()
    
    if controller.config.tts_enabled:
        controller.tts.speak(text, blocking=blocking)


def start_continuous_listening(command_callback: Optional[Callable[[str], Optional[str]]] = None):
    """Start continuous voice control with wake word detection."""
    controller = get_voice_controller()
    controller.initialize()
    
    if command_callback:
        controller.set_command_callback(command_callback)
    
    controller.listen_continuous()


def stop_listening():
    """Stop continuous listening."""
    controller = get_voice_controller()
    controller.stop()


def toggle_stt(enabled: Optional[bool] = None):
    """Toggle speech-to-text."""
    controller = get_voice_controller()
    controller.toggle_stt(enabled)


def toggle_tts(enabled: Optional[bool] = None):
    """Toggle text-to-speech."""
    controller = get_voice_controller()
    controller.toggle_tts(enabled)


def toggle_clipboard_mode(enabled: Optional[bool] = None):
    """Toggle clipboard/typing mode."""
    controller = get_voice_controller()
    controller.toggle_clipboard_mode(enabled)


# CLI interface
def main():
    """Command-line interface for voice control."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Terminal Brain Voice Control")
    parser.add_argument('--listen', action='store_true', help='Start continuous listening')
    parser.add_argument('--speak', type=str, help='Speak the given text')
    parser.add_argument('--transcribe', action='store_true', help='Record and transcribe once')
    parser.add_argument('--clipboard', action='store_true', help='Enable clipboard/typing mode')
    parser.add_argument('--no-tts', action='store_true', help='Disable TTS')
    parser.add_argument('--no-stt', action='store_true', help='Disable STT')
    parser.add_argument('--no-wakeword', action='store_true', help='Disable wake word detection')
    
    args = parser.parse_args()
    
    controller = get_voice_controller()
    
    if args.no_tts:
        controller.config.tts_enabled = False
    if args.no_stt:
        controller.config.stt_enabled = False
    if args.no_wakeword:
        controller.config.wake_word_enabled = False
    if args.clipboard:
        controller.config.clipboard_mode = True
    
    if args.speak:
        controller.tts.initialize()
        speak(args.speak)
    elif args.transcribe:
        controller.initialize()
        text = controller.listen_once()
        print(f"Transcribed: {text}")
    elif args.listen:
        controller.initialize()
        
        def echo_callback(text: str) -> Optional[str]:
            print(f"You said: {text}")
            return f"I heard: {text}"
        
        controller.set_command_callback(echo_callback)
        controller.listen_continuous()
        
        # Keep running until Ctrl+C
        try:
            while controller._running:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        
        controller.stop()
    else:
        parser.print_help()
    
    controller.cleanup()


if __name__ == "__main__":
    main()
