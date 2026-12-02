# Data and the full training recipe

Tynys learns from **open research datasets**. None of the audio is stored in
this repository: it belongs to the people who were recorded, and the licences
do not allow re-publishing it. Everyone who wants to repeat our results
downloads the data from the original source with the steps below.

## 1. Datasets

| Dataset | What we use it for | People / sounds | Licence | Where |
|---|---|---|---|---|
| **Zambia (CIDRZ + Google Health AI)** | TB cough model, questions model (training + 5-fold cross-validation) | 1,828 adults with TB symptoms in 3 Lusaka clinics, recorded at the same time on a recorder and three phones (low, mid, high tier). Lab-confirmed labels (culture / Xpert). Our download (1 Dec 2026): 1,485 recordings; 364 people have recordings and a lab result, 60 of them with TB (the dataset page speaks of audio for 664 people). | Database: ODbL. Contents: (c) original authors | Kaggle: `googlehealthai/google-health-ai` |
| **TBscreen (Kenya)** | External test: other country, other microphones, other people | 149 people with TB + 46 with other lung disease (Nairobi), 3 microphones at once (Pixel phone, boundary mic, condenser mic). | See the dataset's README.md | `https://dataset.cs.washington.edu/shwetak/TBscreen_Dataset.zip` |
| **ESC-50** | Cough detector (coughs vs 49 other sounds) | 2,000 five-second clips, 50 classes | CC BY-NC 3.0 | `https://github.com/karolpiczak/ESC-50` |
| **Coswara** | Cough detector (coughs vs speech and breathing of the same people) | thousands of participants | CC BY 4.0 | `https://github.com/iiscleap/Coswara-Data` |
| COUGHVID (optional) | Cough detector, extra positives | crowd-sourced coughs | CC BY 4.0 | `https://zenodo.org/records/4498364` |
| CODA TB DREAM (optional) | Independent benchmark run by the organisers | 2,143 people, 7 countries | Controlled access (Synapse) | see `docker/coda/README.md` |

**Rules we follow**

* Download only from the official pages above, accept their terms, cite them
  (references at the end).
* The Kaggle terms require an adult to accept them for a minor: a parent
  reads the terms and either creates the account with the student or
  downloads the files.
* CODA data are not available to minors. If the project wants the official
  CODA benchmark, an adult (the supervisor) submits the container under their
  own certified account; the student never receives the CODA audio.
* `data/` and `runs/` are listed in `.gitignore`, so audio and trained
  checkpoints can never be committed by accident.

## 2. Folder layout on your computer

```
tynys/
  data/raw/zambia/        the Kaggle download (metadata CSV + audio folders)
  data/raw/tbscreen/      written by scripts/fetch_tbscreen.py
  data/raw/ESC-50-master/ unzipped ESC-50
  data/raw/coswara/       extracted Coswara folders (the split .tar.gz parts stay in data/raw/coswara_parts/)
  data/clips/<name>/      0.5-second cough clips made by the adapters (clips.npy + clips.csv)
  runs/<name>/            trained models and their measured results
```

## 3. Step by step

Every command runs from the repository folder, inside the Python virtual
environment (`source .venv/bin/activate`). Times are for a laptop CPU; an
Apple-silicon Mac uses its GPU automatically. The code blocks contain only
commands, so they can be pasted into the Terminal as they are: zsh, the Mac
default, would pass a `# comment` to the command as an argument.

### 3.1 Cough detector ("is this sound a cough?")

```bash
python scripts/fetch_detector_data.py
python -m tynys.adapters.public_cough esc50   --root data/raw/ESC-50-master --out data/clips/esc50 --per-class 12
python -m tynys.adapters.public_cough coswara --root data/raw/coswara      --out data/clips/coswara
python -m tynys.train_detector --data data/clips/esc50 data/clips/coswara --out runs/detector \
    --compare docs/baselines/detector_v0.1.json
```

The first command downloads about 860 MB, exactly the files behind the
documented detector result: all 40 ESC-50 coughs plus the first 12 files (by
name) of each other class (628 files), and the Coswara recordings of 18, 19
and 24 April and 5 May 2020.
The detector is tested on a held-out part of these sounds (fold 0); its
threshold is chosen on a separate validation part (fold 1) so that at most
10 % of non-cough sounds are accepted, heard both clean and in a simulated
room. Training adds room echo, background noise and background sounds to the
clips (tynys/data.py, `augment`). `--compare` puts version 0.1 next to the
new detector on the same simulated rooms, using its saved measurement in
`docs/baselines/` (it is used only if the test set is the same); it also takes
any older `detector.pt`. A rerun on another computer can differ in the last
digit (floating-point order on CPU vs GPU).

### 3.2 TB data -> cough clips

Zambia: the dataset is on Kaggle (84 GB). An adult accepts its terms on the
dataset page, creates an API token on kaggle.com (Settings, API) and saves it
with the command Kaggle shows there. `scripts/fetch_zambia.py` then downloads
the metadata and the audio of the 3 phones and the recorder (82 GB; the chest
X-ray images are skipped). It downloads file by file and checks each size, so
it can be stopped and started again; it always leaves 10 GB of the disk free.

```bash
pip install kaggle
python scripts/fetch_zambia.py --list
python scripts/fetch_zambia.py --get
python -m tynys.adapters.zambia --root data/raw/zambia --out data/clips/zambia \
    --detector runs/detector/detector.pt
```

The recordings were labelled by hand at the clinics, so some file names are
irregular (`02-399-0705 (1).wav`, `.WAV`, a missing zero). The adapter reads
the barcode out of each name (`barcode_from_filename`) and uses a recording
only if that barcode has a lab result in the metadata. In our download 144 of
the 1,485 recordings had none and 6 contained no cough; the remaining 1,335
recordings belong to 364 people (one session per person and device: 1,294).

Kenya: only the tables and the raw coughs are needed, about 2.5 GB of the
395 GB archive.

```bash
python scripts/fetch_tbscreen.py --list
python scripts/fetch_tbscreen.py --get "*.csv" "*.md" "*.xlsx" "*/Audio_files/*.wav"
python -m tynys.adapters.tbscreen --root data/raw/tbscreen --out data/clips/tbscreen_forced  --types Forced
python -m tynys.adapters.tbscreen --root data/raw/tbscreen --out data/clips/tbscreen_passive --types Passive
```

Each adapter also writes `clinical.csv` (the answers to the app's questions,
one row per person) and `prepare_report.json` (how many recordings were used
or skipped, and why). In TBscreen only the people who allowed it have raw
audio, so the forced-cough test set has 40 people (35 with TB).

### 3.3 Main result: TB cough model, 5-fold cross-validation by person

```bash
python -m tynys.train_tb --data data/clips/zambia --out runs/tb_cv --final
python -m tynys.clinical --sessions runs/tb_cv/oof_sessions.csv \
    --clinical data/clips/zambia/clinical.csv --out runs/fusion
python -m tynys.clinical --sessions runs/tb_cv/oof_sessions.csv \
    --clinical data/clips/zambia/clinical.csv --out runs/fusion_no_sign_rules --no-sign-rules
```

All recordings of one person are always in the same fold, so the model is
always tested on people it has never heard. `--final` then trains the model
for the app on all the data. `tynys.clinical` compares three models on the
same out-of-fold scores: cough only, questions only, cough + questions. Its
weights follow sign rules from medicine (a symptom can only raise the risk, a
higher BMI can only lower it; `SIGNS` in `tynys/clinical.py`). The third
command fits the same models without these rules, only so that the
documentation can show what the rules change; the app uses `runs/fusion`.

### 3.4 Robustness checks (the judges will ask about these)

A phone the model has never heard: train without one phone (on the other two
phones and the recorder), test on that phone, still with people the model has
never heard.

```bash
python -m tynys.train_tb --data data/clips/zambia --holdout 'device=Phone A' --out runs/tb_xdev_phoneA
python -m tynys.train_tb --data data/clips/zambia --holdout 'device=Phone B' --out runs/tb_xdev_phoneB
python -m tynys.train_tb --data data/clips/zambia --holdout 'device=Phone C' --out runs/tb_xdev_phoneC
```

Another country and other microphones: train on Zambia, test on Kenya.

```bash
python -m tynys.train_tb --data data/clips/zambia --test data/clips/tbscreen_forced --out runs/tb_external
```

### 3.5 Put the models into the app and the numbers into the documentation

```bash
python -m tynys.export --detector runs/detector/detector.pt --tb runs/tb_cv/tb_cough.pt \
    --fusion runs/fusion --app app/models
python -m tynys.report --runs runs --out docs
node scripts/build_docs.mjs
node scripts/screenshots.mjs en kk ru
python -m pytest && npm test && npm run test:e2e
```

`tynys.report` writes `docs/results.json` and `docs/figures/roc.svg`,
`build_docs.mjs` writes `docs/Tynys_Documentation.pdf`, `screenshots.mjs`
takes new screenshots with the real model, and the last line checks that
everything still passes.
`tynys.export` checks every ONNX file against PyTorch before writing it.
`tynys.report` refuses to mark synthetic runs as results, and
`build_docs.mjs` prints "PENDING" for every number that has not been measured.

## 4. Trying everything without the real data

```bash
bash scripts/demo_pipeline.sh
```

runs the whole chain on **synthetic** sounds in about a minute and writes
everything to `runs/demo/` (add `APP=app/models` to put the demo models into
the app). Whenever the app runs a model trained on synthetic data it shows a
yellow "demo" banner: such numbers say nothing about tuberculosis.

The app in this repository contains the real models of section 3 (version
0.3.0): the cough detector from section 3.1 and the TB cough model and
question weights from section 3.3.

## 5. How long the full recipe takes

Measured on 1-2 December 2026 on a MacBook Air (Apple M2, 16 GB), with the
data on an external USB drive and a home internet connection:

| Step | Time |
|---|---|
| Detector data download (3.1) | about 25 min |
| Detector clips and training (3.1) | about 3 min |
| Zambia download (3.2, 82 GB) | about 2 h 20 min |
| Zambia clips (3.2) | about 9 min |
| TB model, 5-fold cross-validation and final model (3.3) | about 23 min |
| Each unseen-phone run (3.4) | about 13 min |
| Kenya download (3.2, 2.5 GB in 28,000 small files) | about 3 h |
| Kenya clips and test (3.2, 3.4) | about 7 min |
| Export, report, documentation, screenshots, tests (3.5) | about 2 min |

A Mac on battery goes to sleep even while a script runs, and an external
drive can then disconnect: keep the Mac on its charger with the lid open.

## 6. References for the data

* Google Health AI and CIDRZ. *Google + CIDRZ Health AI Evaluation Zambia* (dataset, Kaggle `googlehealthai/google-health-ai`).
* Sharma M. et al. *TBscreen: A passive cough classifier for tuberculosis screening with a controlled dataset.* Science Advances, 2024. Code: Zenodo 10431329.
* Piczak K. J. *ESC: Dataset for Environmental Sound Classification.* ACM Multimedia, 2015.
* Bhattacharya D. et al. *Coswara: A respiratory sounds and symptoms dataset for COVID-19 diagnosis.* Scientific Data, 2023.
* Orlandic L., Teijeiro T., Atienza D. *The COUGHVID crowdsourcing dataset.* Scientific Data, 2021.
* Huddart S. et al. *Solicited cough sound analysis for tuberculosis triage testing: the CODA TB DREAM Challenge dataset.* Scientific Data, 2024.
* Jaganath D. et al. *Accelerating cough-based algorithms for pulmonary tuberculosis screening: results from the CODA TB DREAM Challenge.* Open Forum Infectious Diseases, 2025.
