# Tynys: cough-based tuberculosis triage that works offline

*Tynys* (Kazakh *тыныс*, "breath") is a phone app for rural health posts.
A feldsher records five coughs and asks a few routine questions; the phone
decides in about a second, **without internet**, whether the patient should
be sent for a TB test (GeneXpert or sputum). The app explains its decision.

> **Status: research prototype for INFOMATRIX-ASIA 2027 (AI Solutions).**
> Tynys is **not a medical device** and must not be used to diagnose or to
> rule out tuberculosis. Every model in `app/models/` (version 0.3.0) is
> trained on real open data: the cough detector on ESC-50 + Coswara, the TB
> cough model and the weights of the questions on the Zambia data (364
> people, 60 of them with TB). The results below are measured, but on one
> small cohort, and Tynys does **not yet reach the WHO target** for a triage
> test (specificity 41 % instead of 70 %).

| Home | Questions | Recording | Result |
|---|---|---|---|
| ![](docs/screenshots/en-1-home.png) | ![](docs/screenshots/en-3-questions.png) | ![](docs/screenshots/en-4-recording.png) | ![](docs/screenshots/en-5-result.png) |

## Why

* Tuberculosis is again the deadliest infectious disease: 10.7 million people
  fell ill and 1.23 million died in 2024 (WHO Global TB Report 2025).
  About 2.4 million of them were never diagnosed.
* In Kazakhstan the incidence is about 33 per 100,000 (2024), and the country
  is on the WHO list of high multidrug-resistant TB burden countries.
* A village health post (FAP) in Kyzylorda region has no X-ray and no
  laboratory. The nearest GeneXpert is in the district centre. A **triage
  test** decides who needs that trip. The WHO target for a triage test is
  sensitivity >= 90 % and specificity >= 70 %.

## How it works

```
microphone ─► quality check ─► find sound events ─► cough detector (CNN) ─► TB cough model (CNN)
   48 kHz      clipping,          energy envelope,      rejects speech,          one score per cough,
               noise level        0.5 s clips           claps, doors...          averaged per patient
                                                                                        │
answers to questions (age, sex, BMI, cough duration, blood, fever, night sweats, ...) ──┤
                                                                                        ▼
                                                   logistic regression ─► risk + reasons ─► refer / do not refer
                                                   (transparent weights)   ("why?")         threshold for >= 90 % sensitivity
```

* **Two small CNNs** (97,523 weights each). The log-mel spectrogram is computed
  *inside* the ONNX model, so the phone feeds raw samples and training and app
  can never process sound differently.
* **Event detection** is classic signal processing, written twice (Python
  `tynys/segment.py`, JavaScript `app/js/dsp.js`) and tested to give identical
  results.
* **Fusion**: a logistic regression combines the cough score with the answers.
  Each answer's contribution `w · (x − mean) / std` is shown to the health
  worker. If fewer than 75 % of the questions are answered, the cough-only
  model is used.
* **Sign rules from medicine**: the weights are fitted with limits, so a
  symptom (coughing blood, fever, night sweats, ...) can only raise the risk
  and a higher BMI can only lower it. Without them, chance patterns in a small
  cohort made "coughing blood: yes" *lower* the risk. The rules cost no
  accuracy (AUROC 0.80 with and without them); see `tynys/clinical.py`.
* **Threshold** chosen on out-of-fold scores so that at least 90 % of people
  with TB are referred (the WHO minimum sensitivity).
* **Privacy by design**: no server, no account, no analytics. The page's
  Content-Security-Policy forbids sending data to any other site. A recording
  lives only in the phone's memory while its result is on screen; it becomes
  a file only if the health worker presses "Save recording" in the expert
  details. The on-phone log keeps results only (no audio, names or answers).

## Try it

**On a laptop** (Node.js 20 or newer), from the repository folder:

```bash
node scripts/serve.mjs
```

Then open <http://localhost:8080>. Use "Analyse a sample recording" if there
is no microphone. After the first visit the app also works with the network
switched off.

**On a phone**: open <https://lueurn.github.io/tynys/> and choose "Add to
Home screen"; it then starts like an installed app and works offline. This
copy is published from `app/` by `.github/workflows/pages.yml` on every push
to `main`. To publish your own copy from a fork: Settings → Pages → Source:
GitHub Actions (the repository must be public on a free GitHub account).

## Train and evaluate

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/demo_pipeline.sh
```

The last command runs the whole pipeline on synthetic data in about a minute.
The real training (open datasets from Zambia and Kenya, cough detector from
ESC-50 and Coswara) is described step by step in **[docs/DATA.md](docs/DATA.md)**.
After training, `python -m tynys.report` collects every measured number into
`docs/results.json` and `node scripts/build_docs.mjs` puts them into the PDF.

## Results

| What | Data | Result |
|---|---|---|
| Cough detector, AUROC cough vs other sound (held-out recordings) | ESC-50 + Coswara | **0.91** (95 % CI 0.89–0.94) |
| Cough detector: other sounds accepted / real coughs accepted | ESC-50 + Coswara | **14 %** / **82 %** |
| Cough detector in a simulated room with echo and noise: recordings that can give a result, v0.1 → v0.2 | ESC-50 + Coswara, simulated room | **1 % → 75 %** |
| Cough only, AUROC (5-fold cross-validation by person) | Zambia, 364 people (60 with TB) | **0.73** (0.65–0.80) |
| Questions only, AUROC | Zambia | **0.78** (0.71–0.84) |
| Cough + questions, AUROC | Zambia | **0.80** (0.74–0.86) |
| Cough + questions at the app's threshold, one recording: sensitivity / specificity (WHO target ≥ 90 % / ≥ 70 %) | Zambia, 1,294 recordings | **90 % / 41 %** |
| Unseen phone: cough model trained without that phone, AUROC on it (in brackets: the same phone heard in training) | Zambia, phones A / B / C | **0.73 / 0.71 / 0.72** (0.74 / 0.72 / 0.75) |
| Other country: cough model trained on Zambia, tested in Kenya, AUROC | TBscreen, 40 people (35 with TB) | **0.78** (0.59–0.95) |
| Browser = Python (same recording) | demo recording | identical events; logits differ by < 4·10⁻⁵ |
| Analysis time for 5 coughs | headless Chromium on a cloud test computer (not yet on a phone) | 0.55 s |

All numbers are copied from the run outputs into `docs/results.json` by
`python -m tynys.report`; the brackets are 95 % confidence intervals (bootstrap
over people). What it means in practice, at 10 % TB among the people tested:
out of 100 people, 62 are sent for a test instead of 100, 9 of the 10 with TB
are among them, and 1 is missed.

For comparison: in the CODA TB DREAM Challenge (2,143 people, 7 countries) the
best cough-only models reached AUROC 0.69–0.74 and the best cough + clinical
model 0.83; none reached the WHO triage target. Tynys is in the same range,
on fewer people from one country, and does not reach the target either. The
Kenya test is small (only 40 people had forced coughs with audio, 5 of them
without TB), so its confidence interval is wide.

## Tests

```bash
python -m pytest
npm install && npx playwright install chromium
npm test
npm run test:e2e
```

`python -m pytest` runs 78 tests (signal processing, models, metrics,
adapters, downloads, sign rules, export, report), `npm test` runs 19 JavaScript unit tests
and `npm run test:e2e` runs the real app in Chromium (offline mode, browser =
Python). `tests/test_js_parity.py` runs the same recordings through Python and
JavaScript and requires the same answer. GitHub Actions runs everything on
every push (`.github/workflows/tests.yml`).

## Repository map

| Folder | What is inside |
|---|---|
| `tynys/` | Python: audio, event detection, log-mel front end, CNN, training, metrics, fusion, export, report |
| `tynys/adapters/` | one adapter per dataset (Zambia, TBscreen, ESC-50/Coswara/COUGHVID, synthetic) |
| `app/` | the phone app (HTML/CSS/JavaScript, no framework, no build step), models, service worker |
| `app/vendor/ort/` | ONNX Runtime Web 1.31.1 (MIT), so the app runs offline |
| `tests/` | Python, JavaScript and browser tests |
| `scripts/` | demo pipeline, downloaders (cough-detector data, Zambia from Kaggle, TBscreen), local server, screenshots, PDF builder |
| `docker/coda/` | container for the CODA TB DREAM benchmark (submitted by an adult, see its README) |
| `docs/` | documentation, data recipe, model card, consent form, screenshots |

## Responsible use

* [MODEL_CARD.md](MODEL_CARD.md): intended use, limits, what is not yet known.
* [AI_USE_DECLARATION.md](AI_USE_DECLARATION.md): how AI tools were used to build this project.
* [docs/forms/](docs/forms/): consent form and usability questionnaire for user tests
  (adults only, no patients, no recordings kept).

## Data and citations

No audio is included in this repository. Datasets used (details and licences
in [docs/DATA.md](docs/DATA.md)): Google + CIDRZ Health AI Evaluation Zambia
(Kaggle, ODbL), TBscreen (Sharma et al., *Science Advances* 2024), ESC-50
(Piczak 2015), Coswara (Bhattacharya et al., *Scientific Data* 2023),
COUGHVID (Orlandic et al., *Scientific Data* 2021). Benchmark: CODA TB DREAM
Challenge (Huddart et al., *Scientific Data* 2024; Jaganath et al., *Open
Forum Infectious Diseases* 2025).

## Licence

Code and documentation: MIT ([LICENSE](LICENSE)). ONNX Runtime Web: MIT,
(c) Microsoft. Trained model weights inherit the terms of their training
data: use them for non-commercial research only.
