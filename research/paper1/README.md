# Shrota Paper 1 local development pilot

Run from the repository root. The runner uses the supplied experiment ZIP extracted at `artifacts/shrota-paper1-experiments`, the local Saraga data under `datasets`, the research weights under `models`, FFmpeg, the Shrota research environment with torchcrepe, and the installed Ollama model `llama3.1:8b`. Start the model server on loopback. Each run needs a fresh output directory.

```sh
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11543 ollama serve
# In a second terminal
# Once per training corpus, if the frozen window model is absent
.venv/bin/python -m shrota.rhythm_window datasets/saraga-rhythm-hindustani-full models/rhythm-window-60s.json
PYTHONPATH=. .venv/bin/python research/paper1/pilot.py artifacts/paper1-dev-new
PYTHONPATH=. .venv/bin/python research/paper1/check_pilot.py artifacts/paper1-dev-new
```

## Cohort and reference data

The unit is one 60-second excerpt centered on each recording in the existing Hindustani rhythm validation fold. The runner selects the cohort before reading model outputs. It checks waveform and percussion-feature hashes, strips descriptive tags from the audio, uses opaque identifiers, and exports pitch and onset arrays separately from annotation arrays. Pitch is an algorithmic input. Saraga raga and taal metadata and manual tempo and sam annotations supply the reference values. The pilot uses recording-level raga as an excerpt label when the recording has a single raga. Named taal requires a single recording-level label and an annotated metrical segment covering the excerpt. A segment covering the whole excerpt supplies the matra rate and cycle count. Sam scoring also requires the excerpt to lie within the span of the reference timestamps.

Questions use fixed wording for the annotated tasks. The answer key is filled from corpus annotations before scoring. This tests structured identification and cycle count. Open-ended interpretation is reserved for human review. Which questions are available varies by recording and can reveal annotation coverage. Research weights have prior exposure to the corpus. The learned taal classifier was developed for whole recordings and is applied to excerpts here.

## Systems and ablations

| Mode | Inputs and computation |
|---|---|
| metadata | Local Llama 3.1 8B with tradition, excerpt duration, and questions. |
| audio | Opaque waveform → CREPE tiny on the mono mix → HMD raga classifier and Saraga pitch-event tempo/count model. This specialist comparator has no named-taal head. |
| features | Same Llama, decoding settings and metadata as the metadata mode, plus estimated tonic, swara occupancy and acoustic pulse-rate candidates. |
| full | Pilot composition of Shrota modules. The HMD classifier ranks ragas on the Saraga pitch contour, learned decoded phrases provide corroboration, the taal model reads six-band drum features, the class-balanced 60-second drum model estimates matra rate and count, and the accent detector proposes sam timestamps. A raga lead needs either a strict majority of at least two usable 15-second windows or agreement with the sole leading phrase profile. These checks measure internal consistency. Local reference retrieval adds raga context. When multiple taal hypotheses pass their model thresholds, a single documented match to the acoustic cycle count may be reported. An acoustic count takes precedence over one inferred from a named cycle. |
| no_phrases | Skip phrase boundaries, decoding and phrase corroboration at source. |
| no_rhythm | Skip drum feature loading, taal inference, window-level rhythm inference and sam proposals. |
| no_retrieval | Skip knowledge-card retrieval and both directions of the named-cycle/count lookup. Acoustic count estimation remains active. |
| no_verification | Report the first model-ranked hypothesis without the pilot corroboration checks. Intrinsic model thresholds still apply. |

The full arm is the experimental composition in `adapter.py`. Results apply to this configuration. The audio comparator measures a specialist model, and the two LLM arms measure local text-model behavior. No probability calibration was performed. The pilot leaves confidence unset. Exact-answer scores count abstentions as incorrect. The bundled scorer uses the union of observed and predicted labels for macro-F1, so off-target predicted classes can affect its denominator.

## Outputs

`results/metrics.json` contains the supplied A–C metrics. `results/details` contains question-level correctness. `results/pilot-audit.json` includes positive-only phrase recall for supported, fully contained annotations. The corpus provides sparse phrase marks, so it cannot establish event precision. Absolute reference tonic and verified word timing are unavailable on this cohort. Sources, offsets, checksums, model configuration, private answers, and the blinding key stay in the run tree. The review directory contains four matched candidates per recording from B, corresponding local clips, separate blank reviewer sheets and the rubric. Blinding removes explicit system names. Writing style, evidence type and abstention behavior may still suggest the system to a reviewer.

For local expert review, open paths relative to the review directory. Each reviewer fills one sheet independently. The private key is in `private/packets/PRIVATE_blind_key.jsonl`. Reviewer sheets are blank until completed by human raters.

## Rhythm model in the third development run

The full arm estimates cycle count from periodicities in three signals derived from the six drum-onset bands. The count model fits a ridge classifier on 60-second training windows, giving equal total weight to each count and equal weight to recordings within a count. A separate ranker estimates matras per minute conditional on the predicted count. It evaluates beat- and cycle-lag evidence on a 10–300 matras-per-minute grid. Constant onset envelopes yield no drum estimate. The audio comparator continues to use the frozen V18 pitch-event model.

Training uses one central 60-second window per eligible metrical segment in the Hindustani drum training split. Evaluation recordings and their annotations stay outside fitting. The local JSON contains the training recording IDs, class support, source manifest checksum and leave-one-recording-out training diagnostics. The training split has one connected performer group, and some counts occur only once. Window scores are uncalibrated. A unique count-compatible named candidate can still be wrong.
