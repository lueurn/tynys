# AI Use Declaration

INFOMATRIX-ASIA asks every team to say openly how AI tools were used. This
file is our declaration. It has two parts: AI **inside** Tynys (the product)
and AI tools used **to build** Tynys (the process).

## 1. AI inside the product

| Component | Type | Trained by us? | Runs where |
|---|---|---|---|
| Cough detector | convolutional neural network (97,523 weights) | yes, on ESC-50 and Coswara | on the phone (ONNX Runtime Web) |
| TB cough model | convolutional neural network (97,523 weights) | yes, on the Zambia and Kenya datasets | on the phone |
| Risk model | logistic regression (cough score + questions) | yes | on the phone |

* No generative AI, no chatbot and no cloud service is part of the app.
  Nothing a patient says or coughs is sent to any AI service.
* All numbers we report come from our own training runs on the open
  datasets listed in `docs/DATA.md`. AI tools did not produce any data or
  results. The synthetic sounds in `tynys/adapters/synthetic.py` exist only to
  test the software and are never reported as results.

## 2. AI tools used to build Tynys

| Tool | What it was used for | How the result was checked |
|---|---|---|
| Claude (Anthropic), AI coding assistant, December 2026 | Researching competition rules and open TB cough datasets; proposing the architecture; writing the first version of most source files, tests, scripts and documentation drafts | Every file was read and run by the team; automated tests (Python, JavaScript, browser) must pass; Python and JavaScript results are compared number by number; facts about datasets were checked on the original pages and in the downloaded files |
| *(add any other tool, e.g. a translator or Copilot)* | | |

## 3. What the team did

*Fill this in honestly before submission and keep it up to date. Judges may
ask any team member to explain any file.*

* [ ] Chose the problem and the target users (feldsher posts in Kyzylorda region).
* [ ] Read and can explain every source file (`tynys/`, `app/js/`, `tests/`).
* [ ] Downloaded the datasets and ran the training and evaluation (`docs/DATA.md`).
* [ ] Checked the measured results and wrote the conclusions in our own words.
* [ ] Ran the usability test with health workers (`docs/forms/`).
* [ ] Changed or extended the code ourselves (list the main changes):
  * ...
* [ ] Recorded the video and prepared the presentation.

## 4. Responsibility

The team is responsible for every line of code, every number and every claim
in this project, whichever tool helped to write it.
