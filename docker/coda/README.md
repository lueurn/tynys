# Tynys in the CODA TB DREAM Challenge benchmark (optional)

The CODA TB DREAM Challenge keeps its test recordings secret and lets teams
send a Docker container that the organisers run on them ("continuous
benchmarking"). This gives a fair comparison with the published challenge
results (best cough-only AUROC 0.74, best cough + clinical 0.83).

**Who can submit.** Synapse does not give minors access to controlled data,
and the benchmark needs a *certified and validated* Synapse account. The
submission must therefore be made by an adult (for example the project
supervisor) under their own account, following the challenge rules. Do not
share accounts.

**What the container does** (`run_model.py`):

1. reads every 0.5 s cough of a participant from `/input/raw_test_data/`;
2. runs the Tynys cough detector and keeps the accepted coughs;
3. averages the TB cough model's logits (the "cough score");
4. sub-challenge 1: cough-only logistic regression;
   sub-challenge 2: adds the clinical answers from
   `CODA_TB_Clinical_Meta_Info_Test.csv` (mapped to the app's questions);
5. writes `/output/predictions.csv` (`participant,probability`) and copies the
   ONNX models into `/output`.

**Before submitting:** check the codings in `clinical_answers()` (for example,
is `reportedcoughdur` in days? is `sex` written as `Male`/`Female`?) against the
CODA data dictionary, and test locally:

```bash
docker build -f docker/coda/Dockerfile -t tynys-coda .
docker run --rm -v "$PWD/test_input:/input" -v "$PWD/test_output:/output" tynys-coda
```

`tests/test_coda_container.py` runs the same script on a small fake input folder.
