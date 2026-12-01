import numpy as np

from tynys import config as C
from tynys.adapters.synthetic import recording, synthetic_cough
from tynys.segment import cut_clip, extract_clips, find_events, percentile_floor


def burst(seconds, amp=0.3, seed=0):
    rng = np.random.default_rng(seed)
    n = int(seconds * C.SAMPLE_RATE)
    return (amp * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.3 * n))).astype(np.float32)


def place(parts, total_seconds=4.0, noise=0.001):
    x = np.random.default_rng(9).standard_normal(int(total_seconds * C.SAMPLE_RATE)).astype(np.float32) * noise
    for start_s, sound in parts:
        i = int(start_s * C.SAMPLE_RATE)
        x[i:i + len(sound)] += sound
    return x


def test_finds_each_cough_at_the_right_time():
    starts = [0.5, 1.3, 2.1, 2.9]
    x = place([(s, burst(0.25, seed=k)) for k, s in enumerate(starts)])
    events, noise_db = find_events(x)
    assert len(events) == 4
    for e, s in zip(events, starts):
        assert abs(e.onset_sample / C.SAMPLE_RATE - s) < 0.03       # within 30 ms
        assert e.snr_db > 30
    assert noise_db < -50


def test_silence_has_no_events():
    events, _ = find_events(np.zeros(32_000, dtype=np.float32))
    assert events == []


def test_a_click_is_not_a_cough():
    x = place([(1.0, burst(0.008))])                  # 8 ms: shorter than MIN_EVENT_FRAMES
    assert find_events(x)[0] == []


def test_close_bursts_are_one_event():
    x = place([(1.0, burst(0.1)), (1.15, burst(0.1, seed=1))])   # 50 ms gap < 100 ms
    assert len(find_events(x)[0]) == 1


def test_clip_starts_before_the_onset_and_is_padded():
    x = np.arange(1000, dtype=np.float32)
    clip = cut_clip(x, 900)
    assert len(clip) == C.CLIP_SAMPLES
    assert clip[0] == 100                              # 900 - 800 samples of pre-roll
    assert clip[899] == 999 and clip[900] == 0        # zero padding after the end


def test_extract_clips_respects_the_maximum():
    rng = np.random.default_rng(0)
    x = recording(rng, [synthetic_cough(rng) for _ in range(6)], seconds=8.0)
    events, clips, _ = extract_clips(x, max_clips=3)
    assert len(events) == 3 and clips.shape == (3, C.CLIP_SAMPLES)


def test_percentile_floor_matches_the_definition():
    v = np.array([5, 1, 4, 2, 3], dtype=float)
    assert percentile_floor(v, 0) == 1
    assert percentile_floor(v, 50) == 3
    assert percentile_floor(v, 20) == 1               # floor(0.2 * 4) = 0 -> smallest
