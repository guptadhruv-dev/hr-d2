from __future__ import annotations

import numpy as np
import pytest
from helpers import CONFIG

from ibot.config import ConfigError, load_config
from ibot.speech import SAMPLE_RATE
from ibot.speech.audio import InputConditioner, normalized, peak_level


def _tone(rate: int, seconds: float, amplitude: float) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_stereo_48k_mic_with_dc_offset_becomes_clean_16k_mono() -> None:
    rate = 48_000
    left = _tone(rate, 4.0, 0.1) + 0.2
    right = np.full_like(left, 0.2)
    stereo = np.stack([left, right], axis=1)
    conditioner = InputConditioner(rate, gain_db=6.0)
    out = np.concatenate([conditioner(stereo[i : i + 1536]) for i in range(0, len(stereo), 1536)])
    assert 0 <= 4 * SAMPLE_RATE - out.size < SAMPLE_RATE // 20
    last = out[-SAMPLE_RATE:]
    assert abs(float(last.mean())) < 0.01
    assert abs(conditioner.dc_offset - 0.2) < 0.01
    expected_rms = 0.05 * 10 ** (6 / 20) / np.sqrt(2)
    assert np.isclose(np.sqrt(np.mean(last**2)), expected_rms, rtol=0.05)


def test_mic_gain_never_exceeds_full_scale() -> None:
    conditioner = InputConditioner(SAMPLE_RATE, gain_db=40.0)
    out = conditioner(_tone(SAMPLE_RATE, 0.5, 0.5)[:, None])
    assert out.dtype == np.float32 and np.max(np.abs(out)) <= 1.0


def test_quiet_answer_with_offset_is_centred_and_raised() -> None:
    clip = _tone(SAMPLE_RATE, 1.0, 0.02) + 0.3
    out = normalized(clip)
    assert out.dtype == np.float32
    assert abs(float(out.mean())) < 1e-3
    assert np.isclose(peak_level(out), 0.5, rtol=0.02)


def test_near_silent_answer_gain_is_capped_and_silence_is_untouched() -> None:
    hiss = _tone(SAMPLE_RATE, 1.0, 1e-4)
    assert peak_level(normalized(hiss)) < 1e-4 * 32
    assert not np.any(normalized(np.zeros(800, np.float32)))
    assert normalized(np.zeros(0, np.float32)).size == 0


def test_loud_answer_is_brought_down_without_clipping() -> None:
    out = normalized(_tone(SAMPLE_RATE, 1.0, 0.99))
    assert np.max(np.abs(out)) <= 0.51


def test_input_gain_must_be_sensible() -> None:
    assert CONFIG.speech.input_gain_db == 0.0
    with pytest.raises(ConfigError, match="input_gain_db"):
        load_config(overrides={"speech": {"input_gain_db": 60}})
