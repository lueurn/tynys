#!/usr/bin/env bash
# End-to-end run of the whole pipeline on SYNTHETIC data (about a minute on a
# laptop CPU). It checks that every training and export step works before the
# real data are downloaded. The numbers it prints mean NOTHING about TB.
#
#   bash scripts/demo_pipeline.sh                 # writes runs/demo/ (app/ is not touched)
#   APP=app/models bash scripts/demo_pipeline.sh  # also replace the app's models with demo ones
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-runs/demo}
APP=${APP:-$OUT/app_models}
EPOCHS=${EPOCHS:-6}
PY=${PYTHON:-python}

$PY -m tynys.adapters.synthetic --kind detector --out "$OUT/data/synthetic_detector" --n 120
$PY -m tynys.adapters.synthetic --kind tb --out "$OUT/data/synthetic_tb" --n 80
$PY -m tynys.train_detector --data "$OUT/data/synthetic_detector" --out "$OUT/detector" --epochs "$EPOCHS"
$PY -m tynys.train_tb --data "$OUT/data/synthetic_tb" --out "$OUT/tb_cv" --folds 3 --epochs "$EPOCHS" --final
$PY -m tynys.clinical --sessions "$OUT/tb_cv/oof_sessions.csv" \
    --clinical "$OUT/data/synthetic_tb/clinical.csv" --out "$OUT/fusion"
$PY -m tynys.export --detector "$OUT/detector/detector.pt" --tb "$OUT/tb_cv/tb_cough.pt" \
    --fusion "$OUT/fusion" --app "$APP" --note "SYNTHETIC DEMO - results are meaningless"
$PY -m tynys.adapters.synthetic --kind demo-wav --out "$OUT/sample.wav" --seed 1
$PY -m tynys.pipeline "$OUT/sample.wav" --models "$APP"
