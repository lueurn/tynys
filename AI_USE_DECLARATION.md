# AI Use Declaration

INFOMATRIX-ASIA asks every team to say openly how AI tools were used. This
file is our declaration. It has two parts: AI **inside** Tynys (the product)
and AI tools used **to build** Tynys (the process).

## 1. AI inside the product

| Component | Type | Trained by us? | Runs where |
|---|---|---|---|
| Cough detector | convolutional neural network (97,523 weights) | yes, on ESC-50 and Coswara | on the phone (ONNX Runtime Web) |
| TB cough model | convolutional neural network (97,523 weights) | yes, on the Zambia dataset (the Kenya dataset is used only for testing) | on the phone |
| Risk model | logistic regression (cough score + questions) with medical sign rules | yes, on the Zambia dataset | on the phone |

* No generative AI, no chatbot and no cloud service is part of the app.
  Nothing a patient says or coughs is sent to any AI service.
* All numbers we report come from real training runs on the open datasets
  listed in `docs/DATA.md` (who ran them: section 2). No number was estimated
  by a person or an AI tool: `python -m tynys.report` copies them from the run
  outputs into `docs/results.json`, and the PDF documentation takes them from
  there automatically. `README.md` and `MODEL_CARD.md` repeat some of them,
  rounded. The synthetic sounds in `tynys/adapters/synthetic.py` exist only
  to test the software and are never reported as results.

## 2. AI tools used to build Tynys

| Tool | What it was used for | How the result was checked |
|---|---|---|
| Claude (Anthropic), AI coding assistant, December 2026 | Researching competition rules and open TB cough datasets; proposing the architecture; writing the first version of most source files, tests, scripts and documentation drafts | Every file was read and run by the team; automated tests (Python, JavaScript, browser) must pass; Python and JavaScript results are compared number by number; facts about datasets were checked on the original pages and in the downloaded files |
| Claude (Anthropic), working on the team's own Mac through Claude Remote Control, 1-2 December 2026, at the request of a parent | Downloaded the datasets onto the team's flash drive and ran the whole recipe of `docs/DATA.md` (cough detector, Zambia and Kenya adapters, TB model with 5-fold cross-validation, risk model, unseen-phone and Kenya tests, export, report). While doing so it wrote `scripts/fetch_zambia.py`, made `scripts/fetch_tbscreen.py` download in parallel and survive network drops, taught the Zambia adapter the real, hand-typed file names (`barcode_from_filename`), and updated the browser test for the 12-question model | The commands are exactly those of `docs/DATA.md`; the run logs stay on the team's computer (`runs/logs/`); all automated tests pass on the Mac and on GitHub; every number in `docs/results.json` is written by `tynys.report` from the run outputs |
| Claude (Anthropic), in the cloud, 2 December 2026 | Checked the code and results from the Mac. Noticed that the first risk model gave "coughing up blood" a negative weight, added medical sign rules (`SIGNS` and `SignedLogistic` in `tynys/clinical.py`) and refitted the risk model with the commands of `docs/DATA.md` 3.3 from the Mac run's out-of-fold cough scores and answers. Found and fixed a bug that showed the yellow "demo" banner with the real models. Updated the README, model card, data recipe, documentation and screenshots | New tests for the sign rules (the fit without rules equals scikit-learn's); the fit without the rules is reported next to it (`docs/results.json`); the team's own rerun of `docs/DATA.md` must give the same weights |
| *(add any other tool, e.g. a translator or Copilot)* | | |

## 3. What the team did

*Fill this in honestly before submission and keep it up to date. Judges may
ask any team member to explain any file.*

* [ ] Chose the problem and the target users (feldsher posts in Kyzylorda region).
* [ ] Read and can explain every source file (`tynys/`, `app/js/`, `tests/`).
* [ ] Downloaded the datasets and ran the training and evaluation (`docs/DATA.md`).
  The first full run (1-2 December 2026) was done by Claude on the team's
  Mac at a parent's request (section 2). Tick this only after a team member
  has run it again and got the same numbers.
* [ ] Checked the measured results and wrote the conclusions in our own words.
* [ ] Ran the usability test with health workers (`docs/forms/`).
* [ ] Changed or extended the code ourselves (list the main changes):
  * ...
* [ ] Recorded the video and prepared the presentation.

## 4. Responsibility

The team is responsible for every line of code, every number and every claim
in this project, whichever tool helped to write it.
