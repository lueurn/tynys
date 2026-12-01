import numpy as np
import soundfile as sf

from tynys.audio import clipped_fraction, frame_energy_db, load_audio, resample


def sine(freq, sr, seconds=1.0, amp=0.5):
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_resample_keeps_a_sine():
    y = resample(sine(1000, 48_000), 48_000, 16_000)
    assert len(y) == 16_000
    expected = sine(1000, 16_000)
    middle = slice(100, -100)                  # the edges see zero padding
    assert np.max(np.abs(y[middle] - expected[middle])) < 0.01


def test_resample_removes_what_the_new_rate_cannot_hold():
    # 12 kHz cannot exist at 16 kHz (Nyquist = 8 kHz): it must be filtered, not folded
    y = resample(sine(12_000, 48_000), 48_000, 16_000)
    assert np.sqrt(np.mean(y[100:-100] ** 2)) < 0.01


def test_same_rate_is_unchanged():
    x = sine(440, 16_000)
    assert np.array_equal(resample(x, 16_000, 16_000), x)


def test_full_scale_sine_is_minus_3_dbfs():
    e = frame_energy_db(sine(1000, 16_000, amp=1.0))
    assert np.allclose(e, -3.01, atol=0.05)


def test_too_short_signal_has_no_frames():
    assert len(frame_energy_db(np.zeros(100))) == 0


def test_clipped_fraction():
    x = np.array([0.0, 0.5, 1.0, -1.0], dtype=np.float32)
    assert clipped_fraction(x) == 0.5
    assert clipped_fraction(np.zeros(0)) == 0.0


def test_load_audio_mixes_stereo_and_resamples(tmp_path):
    left = sine(500, 32_000)
    stereo = np.stack([left, np.zeros_like(left)], axis=1)
    sf.write(tmp_path / "s.wav", stereo, 32_000, subtype="FLOAT")
    y = load_audio(tmp_path / "s.wav")
    assert len(y) == 16_000
    assert abs(np.max(np.abs(y[100:-100])) - 0.25) < 0.01     # (left + 0) / 2
