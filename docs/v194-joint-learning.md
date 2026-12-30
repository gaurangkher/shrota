# P0: V19.3a / V19.3b / V19.4

All experiments use the existing locally entitled Saraga features. No new
audio, third-party datasets, or trained model artifacts belong in Git.
Research-only authorization is explicit. Previously inspected development
splits are not independent blind tests, and only one connected performer
component is present in each training tradition. Never promote these models
into the default analyzer based on these results alone.

## V19.3a: hard-negative fine-tuning

Load the fingerprint-checked V19.2 parent. Run it only on training recordings
to mine high-scoring local maxima in explicitly known negative regions at
least 250 ms from any positive reference. Retain at most four times the
positive-event count per recording (minimum cap 20). Sample uniformly by
recording, two positive-centered, one mined-negative-centered and one
random-negative-centered chunk per batch. Use balanced positive/negative
logistic loss plus an explicit hard-negative and counterweighted positive
anchor loss. Fine-tune for three epochs of 100 batches, seed 193. Select
parent or candidate by validation-only micro F1 at 70 ms. Evaluate both via
the existing V19.2a event protocol. The child model retains a verified
parent-model manifest fingerprint and can be read by existing sam tooling.

## V19.3b: attack and cycle embeddings

Learn eight PCA components of 110 ms six-band onset patches around
training-only acoustic maxima, capped at 160 uniformly spaced attacks per
recording. This is a learned acoustic shape/timbre representation, **not**
a verified percussion stroke or bol recognizer; there are no stroke labels.
Build 128-bin phase representations of eligible consecutive annotated sam
cycles, combining Fourier magnitudes, six-band onset statistics and attack
embedding moments. Fit a class- and recording-balanced regularized ridge
count classifier using training references only; no absolute period or
metadata label is an input to its count head. Limit training cycles to 160
per recording and classes to >=20 cycles across >=3 recordings. Preserve
Hindustani matra counts and Carnatic published count/subdivision tuples
separately. Compare against the most frequent supported training count.
Score all eligible reference cycles in validation and development test,
including unsupported counts as misses. This is an **oracle-boundary**
diagnostic, not end-to-end cycle recognition.

## V19.4: joint hypotheses

Use validation-selected parent/hard-negative sam model, frozen count
representation, and weak named-taal recording classifier, with corpus and
model fingerprints. Across overlapping 45-second windows, retain competing
score-periodicity candidates requiring at least three cycles in window,
align the observed peaks to each candidate grid, score the inferred
cycle shapes with the count learner, and combine pulse compatibility at
candidate native units with a weak training-only count/name co-occurrence
association. A label is never inferred from count alone. Choose score
threshold and structural weight by validation 70 ms micro F1; compare
against the selected unstructured sam model. No ground-truth boundaries,
period, count, tempo, or names enter inference. Reconcile peaks across
windows; report only intervals between adjacent surviving predictions.
Derive candidate native unit rates from inferred count/duration, including
both published units/min and beats/min for Carnatic. Weak named-taal
filtering is a recording-level hypothesis, not a verified transition.

Evaluate sam as before, and match predicted cycles one-to-one by both
boundaries within 250 ms. Report matched-count accuracy, end-to-end count
recall (all eligible reference cycles denominator), boundary-pair recall,
and matched-only relative period/native-rate error. Native rate targets
are count divided by exact reference cycle duration, not independent
continuous tempo tracks. Conditional errors based on few matched cycles
must not be generalized to uncovered portions. Compare inferred weak name
sets with the frozen recording-head sets; exclude empty metadata. No
default-engine integration, calibrated posterior, strict named taal,
continuous laya track or independent accuracy claim.

## Reproduce locally

Use unique new output paths for repeated runs. The local `-r1` joint reports
include separate native-rate metrics and deterministic count tie-breaking.

```bash
# Choose one cohort; use these values for Carnatic:
# C=carnatic; DATA=datasets/saraga-rhythm-v191b-native-full
C=hindustani
DATA=datasets/saraga-rhythm-hindustani-full
P=models/sam-v192-$C
H=models/sam-v193a-$C
E=models/cycle-v193b-$C.json
T=models/taal-v193-$C-r1.json

.venv/bin/python -m shrota.sam_hard "$DATA" --parent "$P" \
  --allow-research-only -o "$H"
.venv/bin/python -m shrota.sam_model evaluate "$DATA" --model "$H" \
  --allow-research-only -o "artifacts/sam-v193a-$C.json"

.venv/bin/python -m shrota.cycle_embedding train "$DATA" --culture "$C" \
  --allow-research-only -o "$E"
.venv/bin/python -m shrota.cycle_embedding evaluate "$DATA" --model "$E" \
  --allow-research-only -o "artifacts/cycle-v193b-$C.json"

.venv/bin/python -m shrota.joint_learned "$DATA" --parent "$P" --hard "$H" \
  --embedding "$E" --taal "$T" --allow-research-only \
  -o "artifacts/joint-v194-$C-r1.json"
```

## Development findings

Hard-negative refinement improved Hindustani validation F1; Carnatic
validation retained the parent. Count representations beat the majority
baseline on oracle cycles in both cultures. The joint candidate was selected
on validation in both cases, yet decreased development-test sam F1 and
matched only a small fraction of reference cycle pairs. The strong oracle
result identifies boundary recovery as a bottleneck; do not claim
end-to-end count or tempo accuracy from oracle results.
