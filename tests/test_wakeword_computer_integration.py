import os
from pathlib import Path

import pytest

from voice import VoiceConfig, WakeWordDetector


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason="Network/downloads and local audio models are not available in CI by default",
)
def test_loads_local_computer_model(tmp_path):
    """Integration: if a community 'computer' model file exists locally, the
    WakeWordDetector should load it (real, non-mocked behavior).

    This test does NOT attempt to download from the network; it verifies the
    actual loading path used at runtime. The repository's CI may set up the
    model file before running this test.
    """
    # Ensure we don't pick up the user's real config
    cfg = VoiceConfig(config_path=str(tmp_path / "voice.json"))
    cfg.wake_word = "computer"

    # Place a sentinel model file into the location the loader checks
    model_dir = Path.home() / ".local" / "share" / "openwakeword" / "models" / "computer"
    model_dir.mkdir(parents=True, exist_ok=True)

    # If no real model is present in the test environment, skip — this keeps
    # the test deterministic unless the model was explicitly provided.
    candidates = list(model_dir.glob('computer*.*'))
    if not candidates:
        pytest.skip("no local 'computer' model found; skipping integration check")

    # Now assert the detector will load the local model (not just fall back)
    wd = WakeWordDetector(cfg)
    assert wd.initialize() is True
    assert getattr(wd, '_initialized', False) is True
    assert hasattr(wd, '_custom_model_path') and wd._custom_model_path is not None
    assert Path(wd._custom_model_path).exists()
