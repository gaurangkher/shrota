# V19.2 / V19.2a — supervised percussion sam detector

This is local research, not the default analysis engine. Use the authorized
Saraga V19.1b feature directories only under their noncommercial research
terms. Code is Apache-2.0; do not commit or redistribute Saraga data, derived
features, model weights or reports without appropriate rights. No new audio
download or stem separation is needed.

## Method

Train a separate CPU-friendly six-band temporal residual CNN for each
culture/source cohort. Five dilation scales span 6.83 seconds of audio at 100
Hz; the detector is offline/noncausal. Per-recording robust feature scaling
uses only acoustic observations. Sample positive- and known-negative-centered
2.56-second chunks uniformly by training recording; retain context on both
sides. Class-balanced logistic loss ignores all unknown targets. The output
score is not a calibrated posterior; this is a candidate detector, not a
verified sam or named taal prediction.

A single fixed epoch schedule fits training recordings only. Validation
selects the score threshold at 70 ms event F1; tie breaks favor the higher
threshold. A fixed 500 ms refractory period suppresses duplicate peaks before
any use of reference labels. Evaluation accepts the exact frozen manifest
fingerprints and weights checksum; duplicate recording IDs, cross-split
group/audio reuse, invalid feature digests or clocks fail closed. Different
percussion sources are not pooled. Initial V19.1b legacy manifests without a
completion field are supported.

## Run locally

Existing model environments already contain PyTorch; otherwise install the
optional `sam` dependency with `pip install -e '.[sam]'`.

Hindustani (Demucs):

```bash
.venv/bin/python -m shrota.sam_model train datasets/saraga-rhythm-hindustani-full \
  --culture hindustani --allow-research-only -o models/sam-v192-hindustani
.venv/bin/python -m shrota.sam_model evaluate datasets/saraga-rhythm-hindustani-full \
  --model models/sam-v192-hindustani --allow-research-only \
  -o artifacts/sam-v192a-hindustani.json
```

Carnatic (native mridangam):

```bash
.venv/bin/python -m shrota.sam_model train datasets/saraga-rhythm-v191b-native-full \
  --culture carnatic --allow-research-only -o models/sam-v192-carnatic
.venv/bin/python -m shrota.sam_model evaluate datasets/saraga-rhythm-v191b-native-full \
  --model models/sam-v192-carnatic --allow-research-only \
  -o artifacts/sam-v192a-carnatic.json
```

Output paths must be new. For a small smoke test use the pilot corpus and
`--epochs 1 --steps 12`, with separate new output paths. Training defaults
to five epochs of 100 batches of four chunks, seed 19, four CPU threads.
The generated model.json records the validation threshold grid, split/group
counts, fingerprints and loss history. Evaluation is a distinct command;
development-test references are not used in training or threshold selection.

## Evaluation protocol

- Match predicted peaks and exact reference events chronologically, one to one,
  maximizing the number of matches within ±70 ms and ±250 ms.
- Score only known negative/positive frames and a fixed ±250 ms collar around
  reference events; exclude other unknown frames from false-positive accounting.
  Report the count of excluded predictions and evaluated frames. Reference
  annotations may be incomplete, so metrics are conditional on this coverage.
- Report micro precision, recall, F1 and macro recording F1 for each tolerance.
- Compare against an acoustic onset-peak baseline with its own validation-only
  threshold, and against a V19 cycle-grid proxy (45-second windows, strongest
  folded accent projected along the top recurrence candidate). The latter is
  **not** a sam estimate from the V19.1a engine: that engine deliberately does
  not confirm phase. Neither baseline uses reference phase or reference tempo.
- Use `--skip-recurrence` only for quick engineering tests, not comparisons.
- No blind-test claim: prior Saraga work and few independent performer
  components limit generalization. Do not tune from development-test results
  and then present the same split as independent verification. Do not enable
  the detector in the default song-analysis profile until prospective
  independent labels and meaningful improvement support that decision.
