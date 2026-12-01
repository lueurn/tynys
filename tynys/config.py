"""
Central configuration of the Tynys pipeline.

Every "magic number" lives here, in one place. The phone app does NOT have its
own copy: `python -m tynys.export` writes these values into
`app/models/pipeline_config.json`, and the app reads that file at start-up.
This guarantees that training (Python) and screening (phone) process sound in
exactly the same way. `tests/test_config_sync.py` fails if they ever diverge.
"""

# ---------------------------------------------------------------------------
# Audio format
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16_000            # Hz. Every recording is converted to 16 kHz mono.
CLIP_SECONDS = 0.5              # One cough = one 0.5-second window (CODA/Hyfe style).
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)   # 8000 samples
PRE_ROLL_SECONDS = 0.05         # The window starts 50 ms before the cough onset,
PRE_ROLL_SAMPLES = int(SAMPLE_RATE * PRE_ROLL_SECONDS)  # so the explosive start is kept.

# Resampler (audio.resample / dsp.js resample): windowed-sinc interpolation.
RESAMPLE_HALF_WIDTH = 16        # taps on each side of the interpolation point
RESAMPLE_ROLLOFF = 0.95         # low-pass cut-off as a fraction of the output Nyquist

# ---------------------------------------------------------------------------
# Cough event detection (segment.py and app/js/dsp.js implement the SAME rules)
# ---------------------------------------------------------------------------
FRAME_SAMPLES = 400             # 25 ms analysis frame for the energy envelope
HOP_SAMPLES = 160               # 10 ms step between frames
NOISE_PERCENTILE = 20           # background level = 20th percentile of frame energies
ONSET_DB_ABOVE_NOISE = 15.0     # a sound must be 15 dB louder than the background
ABSOLUTE_MIN_DB = -55.0         # ...and louder than -55 dBFS (ignores near-silence)
MERGE_GAP_FRAMES = 10           # active runs closer than 100 ms are one event
MIN_EVENT_FRAMES = 5            # events shorter than 50 ms are clicks, not coughs
MIN_ONSET_DISTANCE_FRAMES = 25  # two onsets must be at least 250 ms apart

# ---------------------------------------------------------------------------
# Recording quality gate
# ---------------------------------------------------------------------------
CLIP_LEVEL = 0.99               # |sample| >= 0.99 counts as clipped (distorted)
MAX_CLIPPED_FRACTION = 0.01     # more than 1% clipped samples -> "too loud"
MIN_VALID_COUGHS = 3            # fewer accepted coughs -> ask to record again
MAX_COUGHS_PER_SESSION = 10     # analyse at most 10 coughs per patient
MAX_RECORDING_SECONDS = 20      # the app stops recording automatically
QUIET_SECONDS = 1.0             # the app first records 1 s of silence (background level)
TARGET_COUGHS = 5               # the patient is asked for 5 coughs; recording stops
STOP_AFTER_LAST_SECONDS = 0.8   # ...0.8 s after the 5th sound, so the last clip is complete

# ---------------------------------------------------------------------------
# Clinical questions
# ---------------------------------------------------------------------------
MIN_ANSWERED_FRACTION = 0.75    # use "cough + questions" only if >= 75% are answered;
                                # unanswered ones get the training median. Otherwise the
                                # "cough only" model is used.

# ---------------------------------------------------------------------------
# Log-mel spectrogram front end (built INTO the ONNX models, see frontend.py)
# ---------------------------------------------------------------------------
N_FFT = 400                     # 25 ms window -> 201 frequency bins
N_MELS = 64                     # mel bands
F_MIN = 50.0                    # Hz
F_MAX = 8000.0                  # Hz (= Nyquist at 16 kHz)
LOG_EPS = 1e-6                  # avoids log(0)
RMS_TARGET = 0.1                # every clip is scaled to the same loudness first
N_FRAMES = 1 + CLIP_SAMPLES // HOP_SAMPLES        # 51 spectrogram columns

# ---------------------------------------------------------------------------
# Training defaults (can be overridden on the command line)
# ---------------------------------------------------------------------------
SEED = 2027
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DETECTOR_EPOCHS = 15
TB_EPOCHS = 25
CV_FOLDS = 5

# Cough detector threshold: the share of NON-cough sounds that may pass it,
# measured on the validation people, heard both clean and in a simulated room.
# Version 0.1 used 2% on clean sounds only; with a laptop in an ordinary room
# it then accepted almost no real coughs (see train_detector.py).
DETECTOR_FALSE_ACCEPT = 0.10

# ---------------------------------------------------------------------------
# Data augmentation (data.py): what a real room and a real microphone do to a
# cough. Applied to cough AND non-cough clips while training.
# ---------------------------------------------------------------------------
AUG_ROOM_PROB = 0.5             # half of the clips get room echo (reverberation)
AUG_RT60_SECONDS = (0.1, 1.0)   # echo fades by 60 dB in 0.1 s (car) to 1 s (corridor)
AUG_DRR_DB = (-5.0, 10.0)       # direct sound vs echo: +10 dB = close, -5 dB = far away
AUG_MIC_PROB = 0.5              # half get a random microphone colouring
AUG_NOISE_PROB = 0.8            # most get background noise ...
AUG_SNR_DB = (5.0, 40.0)        # ... 5-40 dB quieter than the loudest 25 ms of the clip
AUG_HUM_PROB = 0.3              # a third of that noise contains 50 Hz mains hum
AUG_SOUND_PROB = 0.3            # detector only: the background is a real non-cough sound

# WHO target product profile for a TB triage test (community / primary care).
WHO_TPP_MIN_SENSITIVITY = 0.90
WHO_TPP_MIN_SPECIFICITY = 0.70
WHO_TPP_OPT_SENSITIVITY = 0.95
WHO_TPP_OPT_SPECIFICITY = 0.80


def as_dict():
    """All settings the phone app needs, as a plain dict (written to JSON)."""
    keys = [
        "SAMPLE_RATE", "CLIP_SAMPLES", "PRE_ROLL_SAMPLES",
        "RESAMPLE_HALF_WIDTH", "RESAMPLE_ROLLOFF",
        "FRAME_SAMPLES", "HOP_SAMPLES", "NOISE_PERCENTILE", "ONSET_DB_ABOVE_NOISE",
        "ABSOLUTE_MIN_DB", "MERGE_GAP_FRAMES", "MIN_EVENT_FRAMES",
        "MIN_ONSET_DISTANCE_FRAMES", "CLIP_LEVEL", "MAX_CLIPPED_FRACTION",
        "MIN_VALID_COUGHS", "MAX_COUGHS_PER_SESSION", "MAX_RECORDING_SECONDS",
        "QUIET_SECONDS", "TARGET_COUGHS", "STOP_AFTER_LAST_SECONDS", "MIN_ANSWERED_FRACTION",
    ]
    g = globals()
    return {k: g[k] for k in keys}
