# Sample recording

`sample.wav` lets anyone try the app without coughing into a phone (and is
used by the browser tests as a simulated microphone).

* Source: **Coswara** dataset, Indian Institute of Science (IISc) Bangalore,
  https://github.com/iiscleap/Coswara-Data, licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Participant `2jFheyh8bLO5peh0HPYGYjH5N9x2`, folder `20200419`, file `cough-heavy.wav`.
* Changes: one second of very quiet noise was added at the start (the app
  first listens to the background for one second); the sound itself is unchanged.
* This person was in the TEST part of the cough detector's data, so the
  detector never trained on it. Coswara is a COVID-19 study; nothing is known
  about this person and tuberculosis, and the app's TB result for this sample
  is only a demonstration.
