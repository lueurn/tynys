import numpy as np
import pandas as pd

from tynys import config as C
from tynys.data import augment, balanced_weights, participant_folds


def meta_table():
    rows = []
    for p in range(40):
        label = int(p < 10)                       # 10 with TB, 30 without
        for c in range(1 + p % 7):                # different number of coughs per person
            rows.append({"participant_id": f"p{p}", "label": label, "session_id": f"p{p}|A"})
    return pd.DataFrame(rows)


def test_folds_never_split_a_person_and_keep_the_tb_share():
    meta = meta_table()
    folds = participant_folds(meta, n_splits=5, seed=0)
    assert set(folds) == set(meta.participant_id)
    per_fold_tb = pd.Series({p: l for p, l in zip(meta.participant_id, meta.label)}).groupby(folds).sum()
    assert per_fold_tb.min() == 2 and per_fold_tb.max() == 2     # 10 TB people over 5 folds


def test_balanced_weights_give_classes_and_people_equal_say():
    meta = meta_table()
    w = balanced_weights(meta)
    assert np.isclose(w.sum(), 1.0)
    assert np.isclose(w[meta.label == 1].sum(), 0.5)
    per_person = pd.Series(w).groupby(meta.participant_id).sum()
    tb_people = per_person[[f"p{p}" for p in range(10)]]
    assert np.allclose(tb_people, tb_people.iloc[0])


def test_augment_keeps_length_and_is_finite():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(C.CLIP_SAMPLES) * 0.1).astype(np.float32)
    for _ in range(20):
        y = augment(x, rng)
        assert y.shape == x.shape and np.all(np.isfinite(y))
