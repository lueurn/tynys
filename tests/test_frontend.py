import numpy as np
import torch

from tynys import config as C
from tynys.frontend import LogMelFrontend, logmel_numpy, mel_filterbank


def test_filterbank_shape_and_every_band_is_used():
    fb = mel_filterbank()
    assert fb.shape == (C.N_FFT // 2 + 1, C.N_MELS)
    assert np.all(fb >= 0) and np.all(fb.sum(axis=0) > 0)


def test_torch_frontend_equals_the_numpy_reference():
    rng = np.random.default_rng(0)
    waves = (rng.standard_normal((3, C.CLIP_SAMPLES)) * 0.1).astype(np.float32)
    with torch.no_grad():
        got = LogMelFrontend()(torch.from_numpy(waves)).numpy()
    assert got.shape == (3, 1, C.N_MELS, C.N_FRAMES)
    for k in range(3):
        assert np.max(np.abs(got[k, 0] - logmel_numpy(waves[k]))) < 1e-3


def test_loudness_does_not_matter():
    """Clips are scaled to the same RMS first, so a cough recorded from 30 cm
    and from 60 cm gives the same picture (only the shape of the sound counts)."""
    rng = np.random.default_rng(1)
    w = (rng.standard_normal((1, C.CLIP_SAMPLES)) * 0.05).astype(np.float32)
    with torch.no_grad():
        a = LogMelFrontend()(torch.from_numpy(w))
        b = LogMelFrontend()(torch.from_numpy(w * 4))
    assert torch.max(torch.abs(a - b)) < 1e-3
