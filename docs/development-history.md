# Development history and experiment notebook

> Historical commands are run from the repository root. Local recordings, reports, generated models and dataset downloads are not shipped with the public repository; recreate them using the documented steps. Numbers below describe prior experimental runs, not guaranteed fresh-clone results.

# Shrota audio engine

A local Python baseline for inspecting melody and pulse. Audio stays on your machine.
Requires Python 3.10+, NumPy and the FFmpeg executable on PATH. From this directory,
from a repository-local virtual environment. To create one, run
`python3 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`.

## Original quick start (historical)

```sh
.venv/bin/python -m tests.demo demo.wav
.venv/bin/python -m shrota demo.wav -o demo.json
.venv/bin/python -m unittest -v
```

The demo combines a synthesized scale with 120 clicks per minute and a stronger
click every eight pulses. Expect Sa near 165 Hz, a Yaman-compatible note set and
an eight-pulse candidate. It contains neither a performed raga nor a tabla theka.

```sh
.venv/bin/python -m shrota "/path/to/song.mp3" -o song.json
.venv/bin/python -m shrota "/path/to/song.mp3" --sa 220 -o corrected.json
```

Omit -o for JSON on stdout. Output files must be new. Use trusted local files,
preferably song-length excerpts. FFmpeg decodes the first audio stream into
memory as mono 12 kHz PCM. There is no upload service or model download.

```python
from shrota import analyze

report = analyze("song.mp3", sa_hz=220)  # omit sa_hz for estimation
print(report["rhythm"])
print(report["melody"]["notes"][:10])
```

## Version 2 evidence

```sh
.venv/bin/python -m shrota ~/Downloads/Madari.mp3 --window 30 -o rerun.json
.venv/bin/python -m tests.benchmark artifacts/reports/analysis.json rerun.json
```

- Default HPSS uses median filtering and soft masks to split harmonic and
  percussive energy. It cannot isolate the singer. The mix pulse is used when
  available, with an independent percussive estimate. Use --separation mix
  to disable filtering. Use --stems DIR with synchronized vocals.wav and
  drums.wav, or --separation demucs to run an installed demucs command
  (htdemucs, may download weights on first use). External stems must align
  from zero and match duration within 50 ms. The external Demucs invocation
  requires the optional model dependencies in the active Python environment.
- --tracker periodic uses autocorrelation. Auto runs a small neural pitch
  ranker when periodic coverage is below 55%. With HPSS, fallback periodic
  pitches then require agreement with the mix within 2%. --tracker neural
  uses only the ranker. Its 16 hidden units score spectral peaks using
  harmonic and interharmonic power. Rebuild ranker.npz with
  `.venv/bin/python -m shrota.train`. Training uses synthetic harmonic tones,
  bass and noise. This experimental model can miss pure tones or follow
  accompaniment. There is no real-vocal validation yet.
- --contour adds unquantized Hz at 10 ms intervals starting at 40 ms, with
  null gaps. Stable notes need 80 ms within 35 cents of a semitone. Octave
  zero begins at Sa. S r R g G m M P d D n N uses lower case for komal
  Re, Ga, Dha and Ni. M is tivra Ma. Tonic candidates rank persistent
  pitch classes plus fifth and fourth support folded into 110–220 Hz.
  Relative support and overlaps are not probabilities.
- Raga candidates require at least 2 seconds of stable notes, 5 pitch classes
  including Sa with at least 2.5% of stable time each, and 80% set overlap.
  Suppress candidates below 35% pitched or 20% stable coverage, with competing
  tonic support at 85% or more, or low-register dominance on a mix.
  Candidate ordering favors matching interval sequences with gaps up to 160 ms.
  The limited phrases use selected movements from Tanarang's
  [Yaman](https://tanarang.com/raag-yaman/), [Bhairavi](https://tanarang.com/raag-bhairavi/),
  [Malkauns](https://tanarang.com/raag-malkauns/), [Durga](https://tanarang.com/raag-durga/)
  and [Bhoopali](https://tanarang.com/raag-bhoopali/) pages. The shared
  Bhoopali/Deshkar entry tests only Bhoopali movements. Hits are listening
  cues, never a positive identification.
- [Taal background](https://compmusic.upf.edu/examples-taal-hindustani).
  Onset autocorrelation tests 40–200 BPM and displays approximate laya
  bands below 60, 60–119.9 and 120+. For the selected pulse, require at
  least three cycles with repeating, varying accents. Boundary fit is a
  rotation-invariant correlation with equal accents on vibhag starts.
  This heuristic does not model khali, bol identity or sam.
- Sections are fixed windows (--window in seconds, minimum 4) using a shared
  Sa when available. Competing pulses can reflect subdivisions. Confirmation
  flags remain false until independent evidence is available. The overall
  status requires both melodic and rhythmic candidates to reach candidates_only.
  The benchmark measures coverage and bounds, not musical correctness.

## Version 3 — pretrained model adapters and richer musical evidence

The offline NumPy/FFmpeg path remains the default. On a machine with internet,
create a separate Python 3.10 or 3.11 environment and install the optional
model dependencies:

```sh
python3.10 -m venv .venv-models
source .venv-models/bin/activate
python -m pip install -r requirements.txt -r requirements-models.txt
python -m shrota ~/Downloads/Madari.mp3 --separation demucs --tracker crepe \
  --contour -o madari-models.json
```

Demucs loads HTDemucs weights on first use. Shrota runs it with the current
Python interpreter and writes float32 WAV stems via SoundFile, avoiding the
TorchCodec requirement introduced by TorchAudio 2.9's audio-saving API.
If an older installation fails with `TorchCodec is required for
save_with_torchcodec`, update Shrota and install `requirements-models.txt` in
the same environment used to invoke Shrota. No TorchCodec install is needed
for this stem-export path. Direct use of the upstream `demucs` CLI is unchanged.
CREPE is explicitly selected,
runs on CPU and accepts frames with periodicity >= 0.5 and sufficient RMS.
Demucs' 100% progress only marks the end of separation. Shrota then runs
CREPE and computes musical features. The CLI reports stages, elapsed time,
and CREPE frame progress/estimated remaining time on stderr (JSON stays on
stdout or in the output file). For faster exploratory analysis, add
`--crepe-model tiny` (smaller model, potentially less accurate pitches).
The default `--crepe-model full` preserves the previous model and pitch
resolution. Both use a 10 ms hop; `--window` only changes the reporting
sections and does not make pitch estimation faster. `--quiet` suppresses
Shrota's progress (Demucs may still display its own progress).
The model pipeline has been smoke-tested on a six-second Madari excerpt
with Demucs and CREPE installed. This validates execution and stem export,
not full-song melodic or rhythmic accuracy.
Pre-separated vocals and drums are accepted via --stems; bass.wav and other.wav
are optional. All supplied files must be aligned to the mix from zero.

- Tonic evidence now reports independent candidate rankings by source when
  actual stems are present. Offline HPSS reports low/upper frequency proxies
  split at 180 Hz, not isolated instruments. No evidence scores are calibrated.
- Spectral cycle evidence compares repeating low, mid and high band onset
  envelopes over multiple candidate pulses. It requires at least three cycles,
  rejects divisors with similar correlation, and lists alternative integer
  pulse counts for the same cycle duration. It identifies rhythmic recurrence,
  not theka, bol or sam. Each window also exposes percussive-only pulse estimates.
- Pulse-level changes list observed differences between adjacent fixed windows.
  Rational ratios flag related pulse levels; window boundaries are not precise
  musical change points.
- Phrase observations cover additional raga families, including Bihag, Bageshri,
  Desh and Darbari Kanada. They are exact relative interval sequences drawn from
  selected movements on Tanarang's raag pages. They are displayed separately
  from scale candidates and may include coincidences even when quality is low.
- See artifacts/reports/madari-v3-detailed.json for the offline rerun. The global 6.37-second
  recurrence is compatible with six, eight, twelve or sixteen pulses depending
  on the pulse level chosen. None is a confirmed taal. Tonic candidate G is
  supported across the three proxy signals; the raga remains unconfirmed.

Reference implementation sources:
[CREPE](https://github.com/maxrmorrison/torchcrepe),
[Demucs](https://github.com/facebookresearch/demucs),
[Tanarang raga reference](https://tanarang.com/).

## Version 4 — musical evidence and fast reassessment

Reinterpret a saved 10 ms contour without running Demucs or CREPE again:

```sh
.venv/bin/python -m shrota artifacts/reports/analysis_madari_models.json --reassess \
  --harmony-audio ~/Downloads/Madari.mp3 -o artifacts/reports/analysis_madari_v4.json
```

Omit `--harmony-audio` to use only the stored evidence. If supplied, the audio's
duration must match the report within 100ms; the caller must ensure it is the
same recording. `--reassess` preserves the original time windows, pitch
contour and rhythm measurements; it does not run the models. Use `--sa` to
test a different tonic. New audio runs include v4 evidence automatically.
As before, output files must not already exist.

- `melody.raga_hypotheses`: separate duration fit, continuous expected-degree
  support, exact phrase observations, and relaxed phrase matches (at most one
  short inserted or repeated note). Shared catalog phrases are distinguished
  from catalog-specific ones. The ranking score uses heuristic weights, not
  confidence or probability. Quality blockers are retained rather than deleting
  hypotheses. The old `raga_candidates` field is kept as a gated scale-overlap
  view for compatibility; prefer `raga_hypotheses` for interpretation.
- The catalog adds [Asavari](https://www.ragaatlas.com/raga/asavari),
  [Jaunpuri](https://tanarang.com/raag-jaunpuri/),
  [Adana](https://tanarang.com/raag-adana-2/) and
  [Dhani](https://tanarang.com/raag-dhani/). In particular, Darbari and Adana
  share the Kanada descent `g m R S`; it is not unique to Darbari. The added
  templates are illustrative, not exhaustive for any gharana.
- `tonal_framework` and `alternative_tonic_scale_evidence`: tonic pitch class,
  ranked thaat fit and alternative Sa/scale hypotheses. `pitch_gestures`
  counts coarse glide- and oscillation-like contour probes, with examples;
  these are not verified meend, andolan or gamak. `pitch_activity_passages`
  groups tracked pitch separated by at least ~750ms; it is not vocalist
  diarization or confirmed vocal activity.
- `rhythm.pulse_interpretation`: original measured BPM plus a conventional
  moderate-pulse preference among nearly tied candidates, alternative pulse
  ratios and tentative laya. `recurrence_hypotheses` deduplicates recurrence
  durations and reports matra count possibilities and four-beat-bar groupings.
  Taal, sam and theka are still unconfirmed.
- `harmony`: spectral-peak chroma, diatonic key hypotheses and conservative
  one-second triad estimates. Fresh source-separated runs use the other stem
  when available; replay with `--harmony-audio` uses the full mix. Null chords
  indicate insufficient template separation. Not a verified chord progression.
- `analysis_quality.melodic_status` and `rhythmic_status` now separate evidence
  status. Raga and taal confirmation remain false. Synthetic regressions verify
  mechanics and abstention, not accuracy on annotated performances.

Remaining work: validated singer diarization, learned/DTW melodic grammar,
ornament classification, robust chord tracking, tabla bol/sam detection and
annotated raga/taal benchmarks.

## Version 5 — generic per-recording cache and evidence prototypes

Use the same workflow for any MP3, WAV or other FFmpeg-supported audio:

```sh
.venv/bin/python -m shrota '/path/to/any-song.mp3' \
  --separation demucs --tracker crepe --crepe-model tiny --window 15 \
  --cache-dir .shrota-cache -o song-analysis.json
```

The first run creates reusable measurements for that recording. A subsequent
run with the same audio bytes, separation/tracker/model/window settings and
dependency versions loads the extraction cache and reruns interpretation.
The output report always includes the contour when caching is enabled. Different
recording bytes or extraction settings create a separate entry; a `--sa` override
reinterprets the same cached measurements without retracking. Use
`--refresh-cache` to force extraction (e.g. after manually changing model weights).
Cache files are derived from the recording and remain local. When extraction or
measurement semantics change, bump `EXTRACTION_VERSION` in `shrota/cache.py`.

An existing V3/V4 report such as `artifacts/reports/analysis_madari_models.json` is already a
song-specific replay input, not a shared model. You can continue reusing it:

```sh
.venv/bin/python -m shrota artifacts/reports/analysis_madari_v4_rerun.json --reassess \
  --harmony-audio ~/Downloads/Madari.mp3 -o artifacts/reports/analysis_madari_v5.json
```

New reports carry a SHA-256 hash of the original recording and reject mismatched
audio on replay. Old reports without hashes can only check duration, so ensure
you are using the original recording. The cached extraction retains original
time windows and existing rhythm/harmony/percussion measurements; it re-runs
melodic interpretation and pulse hypotheses, not source separation or pitch
inference. Changes requiring new raw audio features require a refresh.

- `phrase_evidence.dtw_count` and `dtw_examples`: constrained note-event DTW
  permits modest time/event warping with fixed Sa-relative endpoints and rejects
  long gaps. Distances are not probabilities and are not currently added to the
  raga rank score. This is a prototype, not full continuous-contour DTW.
- `percussion.profiles`: phase-aligned accent folding across low/mid/high onset
  bands for each observed recurrence and counting. Consistency is leave-one-cycle-out
  correlation; the phase origin is arbitrary and does not identify sam. Fresh
  separated runs use drums; old replays with matching audio use a full-mix proxy.
- Evaluation now accepts independent ground-truth annotations. Create a JSON
  manifest with a report path (relative to the manifest) and only the labels you
  actually know, for example `[{"report":"annotated-report.json","tonic_hz":196,
  "raga":"Yaman","bpm":100,"taal":"Teentaal"}]` (illustrative values, not
  an actual annotated recording). Run:

```sh
.venv/bin/python -m shrota.evaluate annotations.json
```

The evaluator calculates octave-folded tonic error, tie-aware raga top-1/top-3
recall, preferred-tempo accuracy and confirmed-taal accuracy. No dataset is
bundled and no real-world recognition accuracy is claimed. The next phase is
annotated evaluation, timbre-based singer segmentation, verified ornament
classification and percussion bol/sam modeling.

## Version 6 — P1 research baselines

The following run enables every available P1 extraction on arbitrary audio.
Existing V5 cache entries are intentionally invalidated (extraction version 2).

```sh
.venv/bin/python -m shrota ~/Downloads/Madari.mp3 \
  --separation demucs --tracker crepe --crepe-model tiny --window 15 \
  --cache-dir .shrota-cache -o analysis_madari_v6_fresh.json
```

P1 fields:
- `melody.ornaments`: time-stamped meend-, andolan-, gamak- and murki-like
  candidates, based on continuous pitch motion, span and reversals. Pitch jumps
  split contiguous runs. These are not confirmed ornaments.
- `melody.contour_dtw`: continuous Sa-relative DTW at 40 ms resolution.
  Built-in note anchors produce illustrative alignments only. Actual independently
  annotated pitch contours can be searched with a reference bank; bounded
  subsequence search allows duration and octave variations, not arbitrary
  transposition. Matches do not alter raga scores yet.
- `vocalists`: voiced one-second spectral descriptors, conservative anonymous
  two-cluster timbre segmentation and optional named reference classification.
  It cannot reliably separate overlapping voices, determine singer count or
  establish identity. No pretrained singer recognizer is included.
- `tabla`: detected drum-stem transients, spectral/energy descriptors and optional
  labeled bol classification. Canonical Teentaal, Dadra, Keharwa, Jhaptal and
  Rupak patterns are tested against candidate pulse grids when enough classified
  strokes are available. Sam and taal remain hypotheses; variants and subdivisions
  are not yet modeled.
- No acoustic singer or tabla observations are extracted from mix/HPSS proxies.
  Legacy contour reports get explicit unavailable statuses unless supplied with
  aligned independent stems. The onset grid and 10 ms clocks are approximate.

Replay a legacy report without repeating pitch tracking:

```sh
.venv/bin/python -m shrota artifacts/reports/analysis_madari_v5.json --reassess \
  -o artifacts/reports/analysis_madari_v6.json
```

To add audio evidence to a replay, produce isolated stems once, then use
`--vocal-stem /path/to/vocals.wav --drum-stem /path/to/drums.wav`. Duration
is checked but the operator must ensure these are the matching, time-aligned
stems of the original performance. For verified reference matching use a
fresh, fingerprinted extraction. No extra Python packages are required for P1.

### Shared reference manifests

Reference banks are reusable across songs and independent of per-recording
extraction caches. Start with a JSON object of this form (replace illustrative
names, paths, intervals and hash placeholders with actual supplied examples):

```json
{
  "phrases": [
    {"id": "yaman-phrase-01", "raga": "Yaman",
     "report": "references/yaman-report.json", "start_s": 12.0, "end_s": 14.0,
     "sa_hz": 196}
  ],
  "singers": [
    {"label": "Singer A", "audio": "references/singer-a-01.wav",
     "recording_sha256": "REPLACE_WITH_ORIGINAL_RECORDING_SHA256"}
  ],
  "bols": [
    {"label": "dha", "audio": "references/dha-01.wav",
     "recording_sha256": "REPLACE_WITH_ORIGINAL_RECORDING_SHA256"}
  ]
}
```

Use verified annotations, at least two distinct examples per label and at least
two different labels for each acoustic classifier. Prefer multiple performances
per artist, instrument and recording environment. Acoustic references can take
optional `start_s` and `end_s` to clip a longer audio file. Phrase references
can alternatively use `hz` (20–600 contiguous positive pitch values sampled
every 10 ms), `sa_hz` and `recording_sha256` instead of a report and interval.
All paths are relative to the manifest. SHA-256 hashes of original recordings
exclude identical query recordings; manually exclude other encodings of the
same performance too. A reference file's hash is not a substitute for the
source recording hash when it is only a clip. Automatic reference matches
are not probability scores.

```sh
.venv/bin/python -m shrota ~/Downloads/Madari.mp3 \
  --separation demucs --tracker crepe --crepe-model tiny --window 15 \
  --cache-dir .shrota-cache --references references.json \
  -o analysis_madari_with_refs.json
```

### P1 evaluation

Add independent annotations to the V5 evaluation manifest:

```json
[{
  "report": "held-out-report.json",
  "raga": "Yaman",
  "ornaments": [{"kind": "meend_like", "start_s": 3.2}],
  "bols": [{"label": "dha", "time_s": 4.0}],
  "sam": [4.0, 8.0],
  "singers": [{"label": "Singer A", "start_s": 0, "end_s": 10}]
}]
```

Only include exhaustively annotated categories for a recording; an empty
array means no events of that category, not missing annotation. Example
values above are fictional. Run `python -m shrota.evaluate annotations.json`.
P1 metrics include one-to-one onset precision/recall/F1 (150 ms ornaments,
70 ms bols, 120 ms sam), micro-aggregated across annotated recordings, and
time-weighted named-singer accuracy and coverage on non-overlapping annotated
singer intervals. This is not a full diarization error rate. Unavailable
predictions count as misses. Use separate reference and held-out recording sets.

Potential independent benchmark sources (not downloaded or bundled):
- [CompMusic Hindustani raga recognition corpus](https://zenodo.org/records/7278505)
  and [audio](https://zenodo.org/records/7278510) for raga/tonic evaluation.
- [Saraga](https://github.com/MTG/Saraga) for annotated sections, melodic
  phrases and rhythmic cycles/sam; use expert-labeled phrase subsets.
- Tabla Solo Dataset (time-aligned syllabic scores); four-way tabla stroke data
  is useful for broad stroke classes but is not a full bol vocabulary.
- Singer and ornament ground truth requires labeled isolated clips and expert
  annotations; avoid using Shrota-generated predictions as truth.

These are research baselines. Further P1 work requires calibration and model
training/validation on held-out real recordings, real-performance reference
banks, multi-singer/overlap-aware diarization, and expanded tabla vocabulary,
theka variations and rhythmic alignment.

## Version 7 — raga-aware melodic grammar

V7 adds `melody.raga_grammar` (including every time window) and
`raga_grammar_timeline`. Existing V6 extraction caches are compatible: this
is an interpretation change, not new audio extraction.

- **Swara treatment**: stable-note duration, median duration, pitch exposure,
  incoming/outgoing direction, swara-centred ornament candidates, and potential
  resting points (sustained note followed by a low-pitch-coverage gap).
- **Direction and register**: signed semitone transitions, pitch quantiles,
  and octave-relative voiced durations. Auto Sa may be an octave-folded estimate,
  so register is descriptive, not an automatic lower/upper-saptak decision.
- **Pairwise grammar comparisons**: initial documented profiles compare
  Darbari Kanada/Adana and Asavari/Jaunpuri. The rules are data-driven in
  `shrota/raga_grammar.py`, independent of the input song. All other ragas still
  get generic measurements and the previous hypotheses. Exact motif direction
  and register are retained; slow oscillation candidates are associated by
  centre swara. Multiple independent positive cues or conflicting cues remain
  visible; absence of a motif never votes against a raga. Thresholds are
  engineering heuristics, not learned musical probabilities. Repeated
  positive evidence may prefer a candidate **within a pair only**; no
  catalogue-wide re-ranking or confirmed transition.
- **Timeline**: existing window boundaries and global Sa are preserved. A
  change in pairwise preference is reported only when each side lasts two
  adjacent windows or more, without an uncertain window between them.
  This is a candidate change of evidence, not verified raga modulation.
- **Reference evidence**: `--references` now reports independent recording
  support and non-overlapping query matches, globally and per section.
  Two distinct recording hashes and two distinct query passages are required
  for the multi-recording hypothesis status. Same-recording leakage is
  excluded by SHA-256; alternate encodings still need manual exclusion.
- **Evaluation**: `shrota.evaluate` now also reports per-comparison coverage,
  accuracy with abstentions, and accuracy when decided using an independent
  `raga` label. The V5/V6 global metrics are unchanged.

Source-backed initial profile descriptions: [Darbari Kanada](https://tanarang.com/raag-darbari-kanada/),
[Adana](https://tanarang.com/raag-adana-2/), [Darbari at Darbar](https://darbar.org/raga/darbari-kanada/),
[Jaunpuri at Darbar](https://darbar.org/raga/jaunpuri/), and
[Jaunpuri at Tanarang](https://tanarang.com/raag-jaunpuri/).
The profiles paraphrase published distinctions, but these sources do not
validate the numeric thresholds or exact-template classifier.

Reassess a historical report:

```sh
.venv/bin/python -m shrota artifacts/reports/analysis_madari_v6.json --reassess \
  -o artifacts/reports/analysis_madari_v7.json
```

### Build a real phrase reference bank

Use fingerprinted Shrota reports with contour data from **independent**
classical recordings. Have a knowledgeable annotator identify characteristic
phrases, verify Sa, and provide a JSON annotation list. This is an illustrative
format, not actual annotations:

```json
[
  {
    "id": "example-phrase-001",
    "report": "reference-performance.json",
    "raga": "Darbari Kanada",
    "start_s": 40.24,
    "end_s": 42.14,
    "sa_hz": 196,
    "annotation_source": "Name or reference to independent expert annotation"
  }
]
```

Build a portable manifest containing actual pitch values and source hashes:

```sh
.venv/bin/python -m shrota.reference_builder annotations.json \
  -o phrase-references.json
```

The builder rejects duplicate intervals, unvoiced regions, flat contours,
abrupt pitch jumps, invalid clocks, and missing recording fingerprints.
It does not verify the musical label itself; that is the annotator's job.
References should have several independent performances per raga, with
held-out test recordings and no self-labels. Use licensed or appropriately
permitted recordings; no reference audio or real annotations are shipped.

```sh
.venv/bin/python -m shrota /path/to/held-out-song.mp3 \
  --separation demucs --tracker crepe --crepe-model tiny --window 15 \
  --cache-dir .shrota-cache --references phrase-references.json \
  -o held-out-analysis-v7.json
```

V7 still cannot resolve Madaari on the legacy contour alone. The initially
tested pairwise cues are absent under current thresholds, with many local
windows quality-limited. This is a useful diagnostic, not evidence the song
contains none of those ragas. No real labeled corpus has been run yet.

## Version 8 — learned raga model and real classical corpus

The first real-data pilot was imported from the **CompMusic Hindustani Raga
Recognition feature dataset**, curated by Sankalp Gulati, Joan Serrà,
Kaustuv Kanti Ganguli, Sertan Şentürk and Xavier Serra.
Source: https://doi.org/10.5281/zenodo.7278506 (CC BY 4.0).
The complete dataset contains 300 Hindustani recordings across 30 ragas;
the feature archive also includes Carnatic data. This pipeline downloads
only the selected Hindustani pitch/tonic members, not the 3.6 GB archive
or any raw audio. ZIP member CRCs and HTTP range lengths are checked.
Original feature/tonic SHA-256 fingerprints and MusicBrainz recording IDs
are retained in the manifest. The local data is derived from the cited corpus,
not Shrota-generated labels.

### First pilot (already completed)

`datasets/hmd-pilot/manifest.json`: 30 recordings, six ragas (Bageshri,
Bhairav, Bhoopali, Darbari Kanada, Desh and Malkauns), 18/6/6
train/validation/test. Artist-name groups are disjoint across folds. The
test set has only two distinct artist names, so the result is exploratory.

`models/raga-hmd-pilot.json`: trained NumPy multinomial ridge classifier,
using tonic-normalized fine pitch histograms, stable note unigrams,
directed interval bigrams and melodic trigrams. Compare against a
histogram-only classifier with the same split and training procedure.
Recording-level features average up to 64 evenly distributed 15s
windows, with unvoiced gaps respected. No additional Python packages
are required. Model files are plain JSON, not pickle.

`models/raga-hmd-pilot-benchmark.json`: validation and held-out test
metrics and per-recording predictions. Both models got all six held-out
recordings right, which is **not evidence of better sequence accuracy**.
The small validation set cannot calibrate a reliable abstention threshold,
so the model never emits a preferred raga in this pilot.

`models/raga-hmd-pilot-phrase-review.json`: 75 train-only recurring
phrase candidates with examples and timestamps, contrasted against other
training classes. These are weak recording-level labels, not independently
verified pakad annotations. Expert review is needed before converting
them into a `--references` bank. The feature-only corpus does not supply
original audio SHA-256 fingerprints; do not substitute feature hashes
for audio hashes in the V7 reference builder.

### Import a larger 20-raga cohort

Choose an unused output directory. This requests up to five recordings
per class (three training, one validation and one test where available).
The importer tries to find an artist-disjoint balanced split before
retrieving any pitch data. A larger per-raga cap or omission of the cap
uses more available recordings within the selected folds.

```sh
.venv/bin/python -m shrota.corpus --output datasets/hmd-20 \
  --ragas 'Darbari Kanada' Bageshri Malkauns Bhoopali Bhairav Desh \
  'Yaman Kalyan' Bihag 'Ahir Bhairav' 'Alhaiya Bilawal' Bairagi Basant \
  'Bilaskhani Todi' 'Gaud Malhar' Hamsadhwani Jog Kedar Lalit Marwa Madhuvanti \
  --per-raga 5 --workers 4
```

The importer also accepts a locally downloaded full features ZIP using
`--archive /path/to/features.zip` (no network necessary). If remote
imports fail, the partial output directory is preserved and the manifest
is marked incomplete; use a fresh output directory for a retry.
Do not train on incomplete imports. Remote selection uses the pinned
Zenodo archive version and HTTP range support; it requires curl.

```sh
.venv/bin/python -m shrota.raga_model datasets/hmd-20/manifest.json \
  --model models/raga-hmd-20.json --benchmark models/raga-hmd-20-benchmark.json
.venv/bin/python -m shrota.phrase_mining datasets/hmd-20/manifest.json \
  -o models/raga-hmd-20-phrase-review.json
```

To apply a trained model:

```sh
.venv/bin/python -m shrota artifacts/reports/analysis_madari_v7.json --reassess \
  --raga-model models/raga-hmd-pilot.json -o analysis_madari_v8_rerun.json
```

Or add `--raga-model models/raga-hmd-pilot.json` to any fresh/cached run.
The model is opt-in, not built into the engine's default ranker.
`melody.learned_raga` contains separate closed-set ranking, 15-second
window hypotheses, compatible-scale flags, and independent grammar/reference
corroboration. It does not overwrite the existing heuristic ranking.
Even a convergent hypothesis is not a confirmed raga. Classical training
with supplied tonic may not generalize to pop, ghazal or fusion recordings
or inferred tonic; no open-set detector has been validated yet.

Add independently labeled external analysis reports to the existing
`shrota.evaluate` manifest, optionally with a `domain` field (e.g.
"classical", "ghazal", "fusion"). Learned metrics are grouped by domain
and include out-of-catalog cases, coverage, top-1, top-3 and selective
accuracy. The test corpus is not to be reused for calibration.
V8 is interpretation-only and retains the V6/V7 extraction cache version.

## V9 — expanded Hindustani raga coverage

The catalogue now covers **51 named Hindustani profiles**; all 30 CompMusic
HMD labels have separate corresponding profiles. A swara inventory is not
a raga definition: only profiles with phrase anchors can offer phrase
evidence, and neither kind of evidence confirms identity. Yaman and
Yaman Kalyan are retained separately (the latter allows shuddha Ma);
Bhoopali and Deshkar share scale and non-exclusive phrase anchors.

The training importer supports every labeled Hindustani class in CompMusic
HMD (DOI [10.5281/zenodo.7278506](https://doi.org/10.5281/zenodo.7278506)).
Use a new output directory to reproduce a 30-class baseline:

```sh
.venv/bin/pip install 'scipy>=1.11,<2'
.venv/bin/python -m shrota.corpus --all-ragas --per-raga 5 \
  --reuse datasets/hmd-pilot --allow-missing-validation --workers 8 \
  --output datasets/hmd-30
.venv/bin/python -m shrota.raga_model datasets/hmd-30/manifest.json \
  --model models/raga-hmd-30.json --benchmark models/raga-hmd-30-benchmark.json
.venv/bin/python -m shrota.phrase_mining datasets/hmd-30/manifest.json \
  -o models/raga-hmd-30-phrase-review.json
```

Omit `--reuse` if the six-raga pilot data is unavailable. Omit
`--per-raga` and use new dataset/model paths to train on the full corpus.
All folds are globally artist-disjoint. A class without enough artist
groups can lack validation, explicitly reported; calibration then remains
disabled. A multi-class baseline is not production-grade accuracy.

Reinterpret a previously extracted contour without running Demucs/CREPE:

```sh
.venv/bin/python -m shrota artifacts/reports/song_analysis.json --reassess \
  --raga-model models/raga-hmd-30.json -o analysis_new_model.json
```

If Sa is independently established, supply `--sa HZ`. The learned model
does not solve tonic identification. The ranking is closed-set, and the
report separately lists the rule-based profiles absent from that model.
Untrained phrase-supported competing hypotheses can block a preferred
learned result. No universal open-set recognition is claimed.

To add sourced profiles beyond the built-in catalogue, provide
`--raga-catalog path.json`. Its JSON is a list of objects, e.g.:

```json
[
  {
    "name": "New raga name",
    "scale": "SRGPD",
    "source": "https://example.org/replace-with-actual-source",
    "phrases": [[0, 2, 4, 7]]
  }
]
```

Here offsets are semitones relative to Sa, including octave/register.
`phrases` is optional; use an empty list when no reliable phrase grammar
has been established. The extension adds evidence profiles, not trained
classes; adding a learned class requires labeled recordings, a disjoint
evaluation, and retraining. The source URL in the example is a placeholder.
Hindustani and Carnatic traditions require separate labels and grammars;
there is no finite universally accepted list of all ragas.

### Observed V9 baseline results

The local `models/raga-hmd-30.json` was trained on 146 recordings: 87 train,
29 validation, 30 held-out test (23/15/16 distinct artists respectively;
no artist overlap). The sequence classifier achieved 27/30 top-1 and
30/30 top-3; the pitch-histogram-only baseline achieved 22/30 top-1.
One test recording per class is too small for robust generalization.
Khamaj is missing from validation; all 30 classes have train/test examples.
No calibrated acceptance threshold was established. The phrase miner
produced 382 training-only candidate motifs, requiring expert review.

Nirmohiya diagnostics: at manually hypothesized E (164.814 Hz) the new
learned model ranks Yaman Kalyan first while the catalogue ranks Yaman
first (shared phrase evidence). The original estimated Eb (155.563 Hz)
still yields Bilaskhani Todi as the learned top label; neither result is
confirmed. Expanded raga coverage alone does not fix tonic estimation.

## V10 — joint automatic Sa estimation

Previous versions chose Sa using predominant vocal pitch alone, even when
bass and accompaniment tonic measurements were available. The default now
evaluates **all 12 pitch classes**, using measured tuning offsets rather than
forcing A440, and combines:

- Coverage-weighted vocal, bass and accompaniment tonic candidate support;
  HPSS bands are downweighted correlated proxies.
- Weak chroma support (not a claim that Western key equals Sa).
- Sa-relative swara inventory and exact directed phrase compatibility.
- Optional sequence classifier ranking for each candidate Sa, when
  `--raga-model` is provided.

Fusion is a heuristic, not a calibrated probability or a proven tonic
detector. Ambiguous scores retain a provisional Sa for measurement but block
raga preference; both global and section-level reports use the same anchor.
Manual Sa remains authoritative unless deliberately overridden.

```sh
.venv/bin/python -m shrota artifacts/reports/analysis_nirmohiya_rerun.json --reassess \
  --reestimate-sa --raga-model models/raga-hmd-30.json \
  -o artifacts/reports/analysis_nirmohiya_joint.json
```

`--reestimate-sa` ignores an inherited manual Sa only in a reassessment.
Omit it to preserve an existing manually supplied tonic. `--sa HZ` continues
to override estimation. Use `--tonic-strategy melody` for the original
method, including through the cache workflow. Existing extraction cache
entries can be reused; the extraction version and measurements are unchanged.
The new report fields are additive to schema version 8.

Inspect `melody.tonic_estimation` for each pitch-class hypothesis, component
scores, candidate ragas, margin, source weights, and the legacy melody-only
candidates. `melody.sa_source = "estimated_joint"` distinguishes automatic
joint estimation from a manual override or the legacy estimator.

### Observed V10 regression results

- Nirmohiya: vocal-only E-flat (155.563 Hz) becomes automatically estimated
  E (164.544 Hz); Yaman is the top musicological hypothesis (five shared
  phrase hits), and Yaman Kalyan is the learned top class. Both remain
  hypotheses, not a verified reference transcription.
- Madaari: G is retained (195.657 Hz versus 195.998 Hz). Darbari Kanada and
  Adana remain tied in the musicological ranking; the model ranks Malkauns
  first, so no raga is confirmed.

The HMD test partition includes supplied Sa labels but only predominant-pitch
features, not isolated accompaniment or bass. On the 30 test recordings
(within 50 cents, modulo octave):

| Metric | Legacy | Joint |
|---|---:|---:|
| Top-1 tonic | 24/30 | 24/30 |
| Top-3 tonic | 29/30 | 29/30 |
| Learned raga top-1 with estimated Sa | 21/30 | 21/30 |

The joint estimator marked 23/30 as estimated rather than ambiguous;
20/23 of those had the annotated tonic. Supplied Sa yielded 28/30 learned
top-1 on the resampled benchmark contour. This is a small diagnostic, not a
calibrated selective accuracy estimate. The joint method addresses the
multi-source failure in Nirmohiya but does **not** establish an improvement
in pitch-only tonic estimation. A separately validated tonic model and
annotated multi-stem evaluation remain future work.

Reproduce into a new output file:

```sh
.venv/bin/python -m shrota.tonic_benchmark datasets/hmd-30/manifest.json \
  --model models/raga-hmd-30.json -o models/tonic-hmd30-benchmark-rerun.json
```

## V11 — learned tonic, larger corpus, sourced grammar and temporal review

### Training and inference

The dedicated tonic ranker learns a recording-level listwise objective: all
12 candidate pitch-class rotations compete against the annotated Sa.
Features include pitch-class duration, longer sustained notes, note-event
frequency, phrase-start/end proxies, lower-register usage and recurrence.
Artist-group folds are disjoint. The fusion weight is selected on validation,
never the test partition. The ranker is opt-in with `--tonic-ranker`; stem
evidence remains important (ranker contribution capped at 0.15 if isolated
bass/accompaniment evidence exists). Its scores are uncalibrated. Manual Sa
continues to override both estimators.

Full corpus import (300 recordings / 30 labels) reuses already imported
features. Resume an interrupted import using the same settings and
`--resume`; it rejects a changed selection or completed target.

```sh
.venv/bin/python -m shrota.corpus --all-ragas --reuse datasets/hmd-30 \
  --allow-missing-validation --workers 8 --output datasets/hmd-full
.venv/bin/python -m shrota.raga_model datasets/hmd-full/manifest.json \
  --model models/raga-hmd-full.json --benchmark models/raga-hmd-full-benchmark.json
.venv/bin/python -m shrota.tonic_model datasets/hmd-full/manifest.json \
  --model models/tonic-hmd-full.json --benchmark models/tonic-hmd-full-benchmark.json
.venv/bin/python -m shrota.phrase_mining datasets/hmd-full/manifest.json \
  -o models/raga-hmd-full-phrase-review.json
```

With the new full models (or the pilot paths if training is incomplete):

```sh
.venv/bin/python -m shrota artifacts/reports/analysis_nirmohiya_rerun.json --reassess \
  --reestimate-sa --raga-model models/raga-hmd-full.json \
  --tonic-ranker models/tonic-hmd-full.json --temporal \
  -o analysis_nirmohiya_v11_rerun.json
```

### Grammar and local recognition

`melody.raga_grammar.profile_evidence` now holds 22 sourced pedagogical
profiles (Acharya Tanarang references in each profile), including
aroha/avaroha, vadi/samvadi, nyas and selected phrase and ornament anchors.
Measured emphasis/rest/oscillation proxies and phrase hits are separate
from pedagogical definitions. This is a source-backed catalogue, not
expert-reviewed transcription or a calibrated grammar recognizer. Variants
and absence of a motif do not prove the raga is incorrect. The 51 swara
profiles remain available.

`--temporal` measures overlapping 20s windows at 10s hops (configurable
with `--temporal-window` and `--temporal-hop`). Each local window has
separate grammar and learned hypotheses. Positive distinctive phrase
evidence plus sufficient pitch coverage and agreement with a supplied model
are required before a local exact raga preference; related-label family
hypotheses are tracked separately. Persistent runs support potential
transition intervals, never exact transition times or confirmed mixed-raga
labels. The unknown state is preserved; an ambiguous global tonic blocks
all local classification. The learned classifier was trained on recordings,
so local inference remains exploratory.

### Cross-domain benchmark and independent review

`benchmarks/song-review.json` is a recording-specific review queue with
Bollywood, ghazal, fusion and series songs. Documentary sources are leads,
not automatically accepted gold labels. For example, Naushad discusses
several Baiju Bawra ragas in a 1987 interview, while musician commentary on
Ranjish Hi Sahi differs on the Yaman-family variant.

To add a reviewed entry, obtain permission/access to the exact audio and
run Shrota, then have a musician independently annotate the recording
without seeing predictions. Supply `report` relative to the manifest,
`recording_sha256` matching the report, `reviewer`, `review_method`, and
`annotation` with either `sa_hz` or `ragas` (accepted labels). Optional
`segments` is an ordered list of nonoverlapping intervals with
`start_s`, `end_s`, and `ragas`. Set `status` to `reviewed` only after
identification and review. Raga variants and uncertain segments should be
explicitly handled. Documentary sources without rendition verification
remain pending. The evaluator checks exact recording hash and reports
per-domain coverage, tonic and raga accuracy, temporal decisions and
transition interval precision/recall; no self-generated label counts.

```sh
.venv/bin/python -m shrota.song_benchmark benchmarks/song-review.json \
  -o benchmarks/song-review-results.json
```

### Observed full-corpus results

All 300 HMD recordings imported successfully. The 30-class split has 145
train, 70 validation and 85 test recordings (23, 16 and 17 distinct artist
groups, respectively). Khamaj has no separate validation examples; no raga
acceptance threshold was calibrated.

- Learned raga sequence classifier: 77/85 top-1 (90.6%), 84/85 top-3
  (98.8%) using supplied Sa; pitch histogram baseline 64/85 top-1.
- Dedicated tonic ranker: 73/85 (85.9%) pitch-class top-1, compared with
  56/85 (65.9%) for its histogram-candidate baseline at the same feature
  clock. Validation-selected fusion weight 0.75; the dedicated ranker plus
  histogram fusion scored 70/85. These are pitch-class rather than exact
  cent-error results.
- 405 training-only phrase candidates, kept in review status.
- 22 sourced grammar profiles: 18 had corresponding held-out class
  recordings, nine of these had at least one exact positive anchor match.
  13 profiles had matches in other classes. This confirms shared anchors
  and incomplete template coverage, not validated raga identity.
- Synthetic two-part Malkauns/Bhairav fixture: candidate change interval
  brackets the constructed transition; no exact time claimed.
- Nirmohiya retains E (164.544 Hz), Yaman catalogue and Yaman Kalyan learned
  hypothesis; six of 29 overlapping local windows have Yaman-family
  agreement, with two persistent family runs. No exact raga transition.
- Madaari retains G (195.657 Hz); Darbari Kanada/Adana catalogue tie and
  Malkauns learned top rank remain unresolved. No confirmed transitions.

The corpus encompasses the previous pilot, so metrics are artist-disjoint
for this training run but not a new independent external domain dataset.
The review queue currently has nine pending recordings and zero reviewed
gold labels; no Bollywood/ghazal/fusion accuracy can be quoted.

Integrated full-rank automatic Sa benchmark (`models/tonic-hmd-full-joint-benchmark.json`):
legacy automatic tonic 57/85 versus joint + trained ranker 70/85 within
50 cents modulo octave. Automatic-Sa learned raga top-1 improved from 52/85
to 64/85; supplied Sa from the same resampled curves gives 79/85. These
counts use the 10ms benchmark contour, so they differ from the separate
20ms training-feature benchmark above. 83/85 joint estimates passed the
heuristic margin gate, 70 of those were correct; the gate is not calibrated.

## V12 — IndRaga corpus integration (local adapter)

IndRaga (Gaikwad and Joshi, IIT Bombay, DOI [10.5281/zenodo.19978345](https://doi.org/10.5281/zenodo.19978345), CC BY 4.0) describes 526 Hindustani recordings, 76 ragas and 10 thaats, with precomputed pYIN/RMVPE F0, chroma and MFCC features at a 10 ms clock. This release is separate from CompMusic HMD. The adapter currently uses F0 only. Download/extract the feature release locally; the archive was not accessible in the development environment, so the actual upstream filenames and dictionary keys are not yet verified. No IndRaga model or real-corpus accuracy claim exists yet.

Prepare a UTF-8 CSV with columns `id,raga,artist,feature,sa_hz,source_url` from the release metadata. Use the actual recording ID, original raga name, consistent artist grouping (including aliases), local path relative to the extracted feature directory, independently supplied Sa in Hz if available, and archival source URL. Do not invent artist or tonic annotations. Use `--label-map` with a JSON source-label-to-Shrota-label mapping for reviewed spelling/variant equivalences. Do not collapse distinct ragas by scale. `--pitch-key` must match the actual F0 field in the upstream feature dictionary.

```sh
.venv/bin/python -m shrota.indraga datasets/indraga-index.csv \
  --features datasets/indraga-raw --pitch-key rmvpe \
  --output datasets/indraga-reference
```

`rmvpe` here is an illustrative field name; inspect the actual keys first. `.npz` is supported without pickle. Legacy `.npy` object dictionaries require `--trust-pickle` **only** if the downloaded artifact has been verified and is trusted (pickle can execute code). Plain numeric `.npy` arrays also work. Missing artist or reference Sa is excluded and listed in the manifest. An optional `--tonic-ranker models/tonic-hmd-full.json` estimates missing Sa for exploratory raga training, but never creates supervised tonic labels. Review counts, artist identities, duplicate recordings and label mappings before training. Rare labels without three distinct artist groups stay in inventory; a class may still be too small for balanced splits. These are artist-disjoint *within IndRaga*, not proof of cross-corpus independence. Keep HMD and IndRaga separate until a recording/artist identity crosswalk is checked.

```sh
.venv/bin/python -m shrota.raga_model datasets/indraga-reference/manifest.json \
  --model models/raga-indraga.json --benchmark models/raga-indraga-benchmark.json
```

## V15 — ShrotaAnnotator (local independent review)

Launch a dependency-free local listening application. Predictions and documentary leads are intentionally not sent to the reviewer UI. The queue is loaded from `benchmarks/song-review.json`. Local audio is found by the song ID (case-insensitive filename stem); it must match the fingerprint in its exact Shrota report. In the initial development workspace, the local Nirmohiya recording matched the V11 report. Madari's legacy report lacks a fingerprint; regenerate from the original file before review. No audio is uploaded or sampled by the app outside the local machine.

```sh
.venv/bin/python -m shrota.annotator benchmarks/song-review.json \
  --audio-dir ~/Downloads --reviews benchmarks/independent-reviews
```

Open http://127.0.0.1:8765. Select an available recording, listen and enter independently determined Sa, alternative accepted raga names, and optionally nonoverlapping raga segments using the playhead. Record your review method and uncertainties; abstentions are supported as notes-only reviews. Each review is immutable on submission and remains separate from benchmark gold labels. Do not review a song for blind evaluation if you have already seen its predictions; use a different musician. The app is designed for a trusted local machine; it is not an authenticated multiuser service.

To attach another recording, put the audio in the chosen folder under its queue ID, generate a new report from the same file, and set its relative `report` path in the pending queue entry. If no source fingerprint was set, the annotator checks the actual file against the report before allowing submission. Never backfill a hash into an unrelated legacy report.

After a separate curator checks the review, create a selection JSON file like this (illustrative only; not a real reviewed label):

```json
{"nirmohiya":{"reviewer":"musician_01","rationale":"Independent review and recording identity checked"}}
```

```sh
.venv/bin/python -m shrota.annotator benchmarks/song-review.json \
  --audio-dir ~/Downloads --reviews benchmarks/independent-reviews \
  --selection benchmarks/selected-reviews.json --export benchmarks/song-review-reviewed.json
.venv/bin/python -m shrota.song_benchmark benchmarks/song-review-reviewed.json \
  -o benchmarks/song-review-evaluation.json
```

Only explicitly selected non-abstaining, recording-matched reviews become benchmark entries. Keep the original queue and all individual reviews. The curator must reconcile disagreement; this MVP does not automatically adjudicate labels or train on reviews. Treat benchmark gold as holdout, not training data. Future expansion: independent training partition, phrase-level swara/ornament and taal annotation, contributor consent, and multi-reviewer agreement metrics.
