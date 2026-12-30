# V19.4a–V19.5: continuous phase tracking and research hybrid profile

Use the locally authorized Saraga noncommercial research features and models.
Never commit the corpus, generated bundles, trained weights, or reports.
Code remains Apache-2.0. All evaluations are on previously inspected Saraga
development splits, not independent blind tests.

## V19.4a/b: phase and native rate

A sparse semi-Markov-style Viterbi lattice represents an observed acoustic
peak, one of 48 log-spaced period states (0.7–45 seconds), and a chain
maturity state. Acoustic recurrence is obtained from the local onset and
learned peak-score envelopes, and a smoothed period prior uses eligible
training reference intervals only. No true inference-phase, reference count,
or annotated tempo enters the decoder.

One- or two-cycle transitions link observed peaks; transition cost penalizes
period residual, adjacent period-state changes, and missing cycles. The
fixed-phase variant keeps the period state constant within each chain;
adaptive-phase permits a two-bin transition. A background/restart state
permits separate chains. Require three observed anchors before accepting a
chain. Do not synthesize a missing event, extrapolate through gaps, or label
an entire recording metrical. A two-cycle transition is marked unknown for
intra-cycle analysis, not filled with an invisible sam. Phase is represented
compactly as a linear interpolation from zero to one **only** in intervals
between adjacent observed candidate anchors, not as a verified frame-level
phase or independently tracked continuous matra grid.

Use the cycle embedding model to score each eligible predicted interval,
smooth counts with an adjacent-count transition penalty, and derive native
rates from the candidate period and count. Sustained change detection
requires two stable successive intervals on both sides, within one chain,
with either a >=10% period change and consistent count or a stable change
of count; report as possible changes only. A rate/phase estimate is not a
confirmed taal or laya. Hindustani matra rate and Carnatic published
unit/beat rate conventions remain separate.

## V19.4c: weak taal conditioning and ablation

Weak recording-level named-taal candidates from the V19.3 classifier and
training-only count/name co-occurrence scores weight acoustic pulse support
at compatible period states. They are never treated as true segment labels,
nor does a count alone identify a named taal. Compare:

- fixed phase (no period drift, no name conditioning)
- adaptive phase (two-bin drift, no name conditioning)
- taal-conditioned adaptive phase (same drift, weak name weight)

Offsets relative to the frozen sam score threshold are fixed in advance at
-0.1, 0 and +0.1. Choose each stage's best setting by validation micro F1
at 70 ms, then the overall phase candidate versus sam-only on validation.
Development-test metrics do not choose the bundle. Evaluate one-to-one
sam detection (70/250 ms); evaluate cycle pairs and native count/rate
as in V19.4, conditional on predicted boundaries. This records exploratory
ablation results, not new independent evidence.

## Local evaluation

Use new paths if rerunning. Initial bundles without `-r1` are superseded
by the ablation version.

```bash
# For Carnatic use C=carnatic; DATA=datasets/saraga-rhythm-v191b-native-full
C=hindustani
DATA=datasets/saraga-rhythm-hindustani-full
.venv/bin/python -m shrota.phase_tracker "$DATA" \
  --parent "models/sam-v192-$C" --hard "models/sam-v193a-$C" \
  --embedding "models/cycle-v193b-$C.json" --taal "models/taal-v193-$C-r1.json" \
  --bundle "models/rhythm-v195-$C-r1.json" --allow-research-only \
  -o "artifacts/phase-v194-$C-r1.json"
```

The bundle freezes validation stage choices, period prior, thresholds,
model fingerprints and relative paths before reading test labels. Keep
all referenced models beneath its directory. V19.5 validates each digest,
model source/culture, research license and clock before use.

## V19.5: opt-in hybrid analysis

For Hindustani Demucs source evidence:

```bash
.venv/bin/python -m shrota artifacts/analysis_araj_v191a.json --reassess \
  --profile research-rhythm-v195 \
  --rhythm-v195-bundle models/rhythm-v195-hindustani-r1.json \
  --allow-research-only -o artifacts/analysis_araj_v195-new.json
```

For fresh authorized local audio, replace the input with the local file,
remove `--reassess` and use `--separation demucs`. The explicit bundle
flag can also be combined with the existing acoustic/research-full
profile. The Carnatic bundle requires `saraga_native_mridangam_pair`
source evidence, which the standard mix/HPSS/Demucs/user-supplied stems
analyzer cannot attest. It is evaluated through the prepared corpus
pipeline; do not relabel another drum source to bypass the source gate.

The added `rhythm_v195` report field contains:
- status, source, validation-selected method, and bundle/model hashes;
- standalone sam candidates and phase chains, unknown skipped-cycle gaps;
- candidate native count/rate, compact interval phase interpolation and
  sustained possible tempo/count changes;
- direct recurrence agreement and related-level agreement with the earlier
  V19.1a windows, never independent corroboration from the same source;
- recording-level weak names and count-compatible subset.

The existing `rhythm`, `rhythmic_structure`, and quality diagnosis are
not overwritten. Source mismatch, missing features, insufficient acoustic
activity or unsupported phase chains yield explicit abstention. Keep the
profile experimental even where validation selected phase; it is not
production confidence or authorization to deploy. No model is applied
without explicit `--allow-research-only`.

The saved Araj analysis successfully ran through the research profile and
abstained from phase chains. This is an integration test, not a verified
song-specific sam or taal analysis.

## Findings

Fixed-phase Hindustani tracking improved developmental F1 over sam-only,
but adaptive and weak taal-conditioned variants did not generalize to
those recordings. Carnatic validation preferred sam-only even though the
conditioned tracker modestly increased development-test F1. In the
validation-selected joint-phase variant, few or no matched boundary pairs
were found, so the conditional native rate accuracy cannot establish
overall performance. The default analyzer remains unchanged.
