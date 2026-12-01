# Model card: Tynys TB cough triage

*Format after Mitchell et al., "Model Cards for Model Reporting" (2019).
Numbers marked PENDING are filled in by `python -m tynys.report` after the
training on real data; they are never estimated by hand.*

## Model details

* **Models**: (1) cough detector, (2) TB cough model, (3) risk model.
  (1) and (2) are the same small CNN (log-mel front end inside the model,
  4 convolution blocks 16-32-64-128 channels, global average pooling,
  97,523 trainable weights, ONNX opset 18, 1.1 MB each).
  (3) is a logistic regression over the answers to the app's questions plus
  the averaged cough score, with regularisation chosen by nested
  cross-validation.
* **Input**: 5 coughs recorded on a phone (16 kHz mono after resampling,
  each cough a 0.5 s window), plus answers to up to 12 routine questions.
* **Output**: risk on a logistic scale, a decision ("refer for a TB test" or
  not), three risk levels and the three strongest reasons.
* **Version**: 0.2.0 (December 2026, see "Version history"). Developers: the Tynys team
  (INFOMATRIX-ASIA 2027). Licence: MIT for code; model weights for
  non-commercial research only (training data licences).

## Intended use

* **Triage**, not diagnosis: helping a health worker at a rural health post
  decide which adults with cough should be sent for a confirmatory TB test
  (GeneXpert / sputum), where X-ray and laboratory are not available on site.
* **Users**: trained health workers (feldshers, nurses), never patients alone.
* The final decision stays with the health worker. National guidelines win:
  for example, anyone who has coughed for more than 2 weeks is referred
  anyway, and the app says so.

## Out of scope

* Diagnosing or excluding TB; children (no paediatric training data);
  people living with HIV as a separate group (not evaluated); drug-resistant
  TB; monitoring treatment; any use without a health worker.

## Training data

| Model | Data | Notes |
|---|---|---|
| Cough detector | ESC-50 (coughs vs 49 other sound classes), Coswara (coughs vs speech/breathing of the same people) | threshold chosen on a separate validation fold for <= 2 % false accepts |
| TB cough model | Zambia, Google + CIDRZ (adults with TB symptoms, 3 clinics, 3 phones + recorder, culture/Xpert reference) | 5-fold cross-validation split by person |
| Risk model | same people, answers mapped to the app's questions | weights and threshold from out-of-fold scores only |
| External test | TBscreen, Kenya (other country, 3 other microphones) | never used for training |

## Evaluation (all per person, 95 % bootstrap confidence intervals)

| Measure | Result |
|---|---|
| Cough detector AUROC, held-out recordings (ESC-50 + Coswara, 1,161 clips) | 0.91 (0.89-0.94) |
| Cough detector: non-cough sounds accepted / real coughs accepted | 14 % / 81 % |
| Cough detector, simulated room with echo and noise: recordings that can give a result (3 of 5 coughs accepted) | 78 % (version 0.1: 1 %) |
| TB cough model AUROC, cross-validation | PENDING |
| Cough + questions: sensitivity / specificity at the chosen threshold | PENDING |
| Unseen phone (leave-one-phone-out) AUROC | PENDING |
| External test (Kenya) AUROC | PENDING |
| Meets WHO triage target (sens >= 90 %, spec >= 70 %)? | PENDING |

Reference point: in the CODA TB DREAM Challenge the best cough-only AUROC was
0.69-0.74 and the best cough + clinical AUROC 0.83; no team met the WHO
target. We expect results in this range, not better.

## Version history

* **0.2.0** (1 Dec 2026): the first test with a laptop in an ordinary room
  showed that the 0.1 cough detector rejected every cough. Cause: it was
  trained on clean recordings made close to the mouth and used a very
  strict threshold (2 % false accepts on clean sounds). The detector is now
  trained with simulated room echo, background noise and background sounds,
  and its threshold lets 10 % of non-cough sounds pass, measured on sounds
  heard both clean and in a simulated room. `tynys.train_detector --compare`
  tests both versions on the same simulated rooms (docs/results.json).
* **0.1.0** (Nov-Dec 2026): first version.

## Ethical considerations

* **Missed TB is the worst error.** The threshold is set for >= 90 %
  sensitivity, and the result screen tells the health worker to refer anyway
  if the clinical picture suggests TB.
* **Privacy**: everything runs on the phone; no server; the security policy
  blocks sending data. The on-phone log keeps results only.
* **Fairness**: the training data come from Zambia and Kenya. Coughs of
  people in Kazakhstan, other phones and other languages may differ; the
  model has **not** been validated in Kazakhstan. A local validation study
  approved by an ethics committee would be required before any real use.
* **Infection control**: recording coughs spreads droplets; the app reminds
  the health worker to record in a ventilated room or outdoors with a
  respirator.

## Limitations

* Cough sound alone carries weak information about TB (published AUROC
  about 0.7); the questions add most of the accuracy.
* Labels come from sputum tests, which themselves miss some TB.
* Phone microphones differ; results can drop on a phone the model has not
  heard (we measure this with the leave-one-phone-out test).
* The model sees 0.5 s cough windows and does not use breathing or speech.
