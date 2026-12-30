# V19.2b and V19.3 — cycle-aware sam and weak-label taal research

Both stages use only local authorized V19.1b percussion features. Keep all
Saraga derivatives, weights and reports out of Git; research-only opt-in is
required. These experiments do not change the default analyzer.

## V19.2b: frozen-model cycle-constrained decoding

Use the existing V19.2 score stream, not a new trained neural model. Estimate
recurrence from label-blind score peaks in 45-second windows (22.5-second
hop), using FFT autocorrelation, a minimum recurrence strength, and candidate
lags between 0.8 and 20 seconds (also requiring at least three cycles per
window). A smoothed interval histogram uses only training reference pairs
with at least 70% known intervening frames. Rank acoustic recurrence with an
optional training-prior weight. Fold observed peaks onto candidate phase,
allow bounded local deviation, require adjacent-cycle support, avoid
inventing absent events and suppress duplicates at window joins.

Select threshold, prior strength, and phase tolerance by validation 70 ms
micro F1. Compare the best constrained decoder with the original
validation-frozen unconstrained threshold; prefer the latter unless the
constrained version improves validation F1. No evaluation reference period,
phase, or named label enters decoding. This is not hard-negative retraining
or an adaptive tempo tracker. The previously inspected development-test
split remains exploratory.

```bash
.venv/bin/python -m shrota.sam_cycle datasets/saraga-rhythm-hindustani-full \
  --model models/sam-v192-hindustani --allow-research-only \
  -o artifacts/sam-v192b-hindustani.json
.venv/bin/python -m shrota.sam_cycle datasets/saraga-rhythm-v191b-native-full \
  --model models/sam-v192-carnatic --allow-research-only \
  -o artifacts/sam-v192b-carnatic.json
```

## V19.3: weakly supervised recording-level named taal

Native metadata may list multiple named taals per recording, particularly
Hindustani. Do not label every window with a recording's taal, infer named
taal from cycle count, or treat missing metadata as "no taal". This is
multi-label recording classification for both traditions, with independent
heads rather than mutually exclusive softmax.

Features only see the six-band onset matrix: robust per-recording scaling,
50 Hz mean pooling, 40-second overlapping acoustic moments, relative
autocorrelation across logarithmic lag bins, pulse/cycle recurrence
descriptors, and median/IQR pooling over the recording. No annotated tempo,
sam targets, recording duration metadata, performer IDs or named label
information enters features. Class-balanced regularized logistic heads fit
training recordings only. Require >=3 training positives and at least one
training negative per label; require both positive and negative validation
examples to calibrate its threshold. Disabled labels remain unsupported,
not negative evidence at inference. Score thresholds optimize validation
per-label F1, not calibrated posterior confidence. Empty metadata is excluded
from the weak-label evaluation; other unsupported labels remain false
negatives in the all-label metrics. The model can abstain.

Compare with a class-prevalence baseline using per-label validation
thresholds and a stronger constant top-k training-prevalence label set,
with k selected using validation all-label micro F1. Report both
all-label and calibrated-label-only micro F1, exact-set accuracy,
prediction coverage and per-label counts. This benchmark assumes unlisted
labels are absent only within nonempty recording metadata and cannot
establish verified segment-level recognition.

```bash
.venv/bin/python -m shrota.taal_model train datasets/saraga-rhythm-hindustani-full \
  --culture hindustani --allow-research-only -o models/taal-v193-hindustani-r1.json
.venv/bin/python -m shrota.taal_model evaluate datasets/saraga-rhythm-hindustani-full \
  --model models/taal-v193-hindustani-r1.json --allow-research-only \
  -o artifacts/taal-v193-hindustani-r1.json

.venv/bin/python -m shrota.taal_model train datasets/saraga-rhythm-v191b-native-full \
  --culture carnatic --allow-research-only -o models/taal-v193-carnatic-r1.json
.venv/bin/python -m shrota.taal_model evaluate datasets/saraga-rhythm-v191b-native-full \
  --model models/taal-v193-carnatic-r1.json --allow-research-only \
  -o artifacts/taal-v193-carnatic-r1.json
```

Use new output paths when rerunning. The `-r1` reports include the stronger
top-k comparator; earlier local reports are exploratory superseded outputs.
Manifest fingerprints and feature hashes are checked against the frozen
model. The optional `infer_recording` function returns unconfirmed
recording-level candidates for the matching source and tradition only.

## Interpretation

Cycle-constrained decoding slightly improved Hindustani micro F1 at 70 ms,
while trading recall for precision. Carnatic validation selected the
original unconstrained model. The taal learner did not outperform the
stronger top-k prior in either tradition. Hindustani has only four
named-label development-test recordings; Carnatic prediction is dominated
by Adi. These results do not justify promotion into the default analysis or
claiming reliable named taal recognition. More independent performer groups,
rare-taal examples, and section-level annotated transitions are needed.
