# V19.6 — Independent rhythm generalization and validation

This stage extends the P0 independent-review protocol. It is a benchmark
implementation, not evidence that any learned detector generalizes. All
audio, analysis reports, frozen predictions and annotated gold are local,
rights-cleared and Git-ignored. Never fetch protected recordings or assign
gold labels from Shrota predictions.

## Blind protocol

1. Register exact previously unseen local recordings in a new private P0
   manifest. Separate artists, performance sessions, remasters/alternate
   renditions and corpus overlaps across splits. Use at least three
   independent groups per domain when possible.
2. Audit exact hash overlaps against prior training/development manifests
   and local diagnostic analyses. Additional manual auditing is required
   for names, alternate edits and unknown recording fingerprints. Do not
   move Araj, Tere Ishq Mein, Nirmohiya or Madari into blind_test.
3. Generate reports with identical frozen models/settings per source cohort.
   Freeze predictions and exact report fingerprints before consensus
   annotation and before looking at gold. The local JSON file is not a
   trusted timestamp or cryptographic proof of researcher blindness;
   retain it with independent reviewers/curator as part of the protocol.
4. Use the existing ShrotaAnnotator UI (see p0-benchmark.md), two distinct
   reviewers and a separate curator. P0 now accepts optional theka pattern
   label, laya category, tali/khali timestamps (complete coverage only
   if exhaustive), and native count/subdivision with explicit tempo unit.
   Theka is a short reviewer label, not a bol transcription. Do not
   conflate native counts with Hindustani matras.
5. Export P0 consensus gold and evaluate against the frozen manifest.
   Never choose hyperparameters on the blind split. Preserve missing and
   abstained predictions in coverage accounting.

Example commands (replace private paths with the actual authorized files):

```bash
.venv/bin/python -m shrota.rhythm_benchmark audit benchmarks/p0-local.json \
  --split diagnostic \
  --exposure datasets/saraga-rhythm-hindustani-full/manifest.json \
  --exposure datasets/saraga-rhythm-v191b-native-full/manifest.json \
  --exposure benchmarks/p0-local.json

.venv/bin/python -m shrota.rhythm_benchmark freeze benchmarks/new-held-out.json \
  --split blind_test --attest-exposure-audit \
  --exposure datasets/saraga-rhythm-hindustani-full/manifest.json \
  --exposure datasets/saraga-rhythm-v191b-native-full/manifest.json \
  --exposure benchmarks/p0-local.json \
  -o benchmarks/rhythm-v196-frozen.json

.venv/bin/python -m shrota.benchmark_p0 export benchmarks/new-held-out.json \
  --audio-dir /path/to/authorized/audio --reviews benchmarks/new-reviews \
  --selection benchmarks/new-selection.json --output benchmarks/new-gold.json

.venv/bin/python -m shrota.rhythm_benchmark evaluate benchmarks/new-gold.json \
  --frozen benchmarks/rhythm-v196-frozen.json -o artifacts/rhythm-v196-evaluation.json
```

Include every other previously inspected recording or training manifest
using repeatable `--exposure` arguments. A single matching hash rejects a
blind freeze. Exact hash absence does not prove no exposure. The blind
manifest must be pending consensus at freeze time, and its roster and
source/report hashes must not change after freezing.

## Metrics

- Compare fixed-threshold acoustic accent peaks, strongest folded V19 grid
  proxy, V19.5 standalone candidates and V19.5 phase anchors on identical
  complete sam reference intervals. These are candidate detectors, not
  verified downbeat or sam labels.
- Report micro precision, recall, F1 at 70/250 ms and macro recording F1,
  plus available and nonempty prediction coverage. Unavailable methods are
  empty candidate sets, not skipped gold; explicitly report availability.
  Empty denominators are null, not perfect accuracy.
- Compare cycle boundary pairs at 250 ms, native count coverage and
  selective/all-reference accuracy, and median relative tempo error
  conditional on covered segments. No conversion from generic pulse rate
  to matra or from native count to a named taal.
- Slice by domain, extraction source and frozen bundle fingerprint; do not
  pool diagnostic with blind. No probability reliability plot is available
  because detector scores are not calibrated probabilities.
- Theka, tali, khali, timestamped names and categorical laya annotations
  are acquisition targets, not measured outcomes of an absent detector.
  They remain explicitly unsupported. A local independent annotation
  dataset is needed before contextual modeling and calibration.

## Current audit

The existing P0 local manifest contains four diagnostic items, zero blind
items and zero independent rhythm consensus records. Three exact reports
are pending review; one lacks a verified matching rendition fingerprint.
The audit explicitly tracked 126 unique previously exposed recording
hashes from the two prepared Saraga cohorts and the diagnostic manifest.
These are readiness counts only, not model accuracy.
