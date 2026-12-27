# V19 / V19.1 — continuous percussion evidence

V19 extracts six frequency-band positive log spectral flux streams from local
mono audio decoded at 12 kHz. The 40 ms centered Hann frame has a 10 ms hop;
the first frame center is 20 ms. Each band is measured independently (0–150,
150–350, 350–800, 800–1600, 1600–3200 and 3200–6000 Hz). The first value is
zero because there is no previous spectrum. The envelope is a feature matrix,
not a waveform, instrumental transcription or set of verified percussion events.
It remains private with the other recording-level artifacts.

V19.1 independently searches for periodic pulse hypotheses at 40–300 BPM
without using melody or prior pitch-derived tempo. Locally normalized onset
bands contribute to lag-dependent normalized autocorrelation. Overlapping
45-second windows (20-second hop by default) search candidate periods with
at least three repetitions, reject similar shorter integer divisors, and
require consistent contrasting multiband accent profiles. Similar cycle
durations are deduplicated, while competing pulse countings remain visible.
Adjacent-window agreement is descriptive, not independent corroboration.
Scores are heuristic, not probabilities. Tempo changes, weak attacks,
syncopation, longer cycles and polyrhythm may cause abstention or errors.
Neither recurring accents nor an arbitrary phase origin establishes taal,
matra unit, sam, laya or downbeat.

## Quick standalone analysis

This avoids pitch tracking and other analysis modules:

```bash
python -m shrota.percussion_v19 ~/Downloads/Araj.mp3 \
  --source hpss -o artifacts/percussion_araj_v191.json
```

- `--source hpss` uses a percussive proxy, not isolated drums.
- `--source mix` uses the original mix and is less specific.
- `--source demucs` runs local source separation; model dependencies required.
- `--drum-stem /path/to/drums.wav` accepts a user-attested aligned local stem,
  checks its length against the recording and records the stem fingerprint.
  Duration is not proof of alignment or identity.
- `--summary-only` omits the feature matrix, retaining clock and hypotheses.
- `--window 45 --hop 20` controls analysis windows.

## Full analysis and cache

```bash
python -m shrota ~/Downloads/Araj.mp3 --separation demucs \
  --tracker crepe --percussion-v19 --advanced --cache-dir .shrota-cache \
  -o artifacts/analysis_araj_v191.json
```

The opt-in flag adds `percussion_v19` to the report. Its measurements are
retained on extraction cache replay. The flag has a distinct cache identity
from legacy reports; previous caches do not have continuous onset features.
For a prior report with a saved contour, use `--reassess --percussion-v19
--drum-stem path/to/drums.wav` or replay an existing V19 report. Reassessment
without stored features or an explicit aligned stem fails rather than
fabricating continuous onsets from old sparse transients.

## Evaluation

P0 evaluation reports V19.1 cycle hypothesis coverage and top-1 period
accuracy within 5% of the median independently annotated sam spacing,
separately for isolated and proxy inputs. Only fully annotated locally
steady intervals with at least two sam events qualify; overlapping windows
are correlated observations, not independent recordings. V19.1 remains a
candidate generator pending independent reference data. No model is fitted
or verified named taal/sam claimed. Future V19.2 can use aligned labels for
supervised phase detection; current onset features should not be mistaken
for annotations.

Controlled synthetic impulse-envelope tests cover clock alignment, silence,
flat pulse rejection, recurring accent period and alternate countings. A
local Araj HPSS smoke run measured 25,210 frames over 12 overlapping windows;
this only verifies execution, not musical correctness.
