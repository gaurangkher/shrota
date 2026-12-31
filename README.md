# Shrota · श्रोता

**Evidence-driven music information retrieval for Indian music.**

Shrota is an experimental, local-first Python engine for understanding the musical structure of recordings. It combines acoustic signal processing, learned melodic models, and Hindustani musicological knowledge to produce inspectable evidence rather than unsupported musical claims.

> Research prototype (alpha). Raga, taal and transition outputs are hypotheses, not certified transcriptions. Recognition is strongest on the classical corpus used for development; generalization to film music, ghazal and fusion is still being evaluated.

## What it does

- Estimates predominant pitch, tonic (Sa), swaras, melodic phrases and ornamentation proxies.
- Ranks raga hypotheses using melodic structure, grammar evidence and optional learned models.
- Estimates tempo, pulse levels, rhythmic cycle candidates and laya changes.
- Extracts harmony, percussion and arrangement evidence; supports optional vocal/drum separation.
- Explores temporal raga hypotheses, including ambiguous and unknown regions.
- Saves JSON evidence, reuses content-addressed measurements and reassesses prior contours.
- Supports independently annotated, recording-specific evaluation through **ShrotaAnnotator**.

The engine does not yet provide verified lyric interpretation, certified instrument or singer recognition, or conclusive raga/taal labels for arbitrary recordings.

## Quick start

Requires Python 3.10+ and [FFmpeg](https://ffmpeg.org/download.html) on `PATH` (for example, `brew install ffmpeg` on macOS or `sudo apt-get install ffmpeg` on Ubuntu).

```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .

# Generate a synthetic, copyright-free demonstration signal
python examples/generate_demo.py artifacts/demo.wav
shrota artifacts/demo.wav --contour -o artifacts/demo.json

# Analyze a recording you are authorized to use
shrota /path/to/recording.mp3 --contour --temporal -o artifacts/recording.json
```

The baseline needs only NumPy and FFmpeg. No model or recording is uploaded. The included synthetic-data pitch ranker works offline. For trained model adapters and research tooling:

```bash
python -m pip install -e '.[research]'
python -m pip install -e '.[models]'  # Optional Demucs + CREPE; larger dependencies
shrota /path/to/recording.mp3 --separation demucs --tracker crepe \
  --crepe-model tiny --cache-dir .shrota-cache --contour -o artifacts/recording-models.json
```

Demucs may download its own model weights. Optional model dependencies vary by platform; consult [usage](docs/usage.md) and the upstream projects. The Python API is also available:

```python
from shrota import analyze

report = analyze("recording.mp3", contour=True)
print(report["melody"]["sa_hz"])
print(report["melody"]["raga_hypotheses"])
print(report["rhythm"])
```

## Research architecture

```mermaid
flowchart TD
  A[Local recording] --> B[Decode / separation]
  B --> C[Pitch and tonal evidence]
  B --> D[Onsets and rhythm]
  C --> E[Joint Sa estimation]
  E --> F[Raga grammar and learned ranking]
  F --> G[Temporal hypotheses]
  D --> H[Pulse and cycle hypotheses]
  G --> I[JSON evidence report]
  H --> I
  J[Public or authorized corpus] --> K[Artist-disjoint training]
  K --> E
  K --> F
  L[Independent listener] --> M[ShrotaAnnotator]
  M --> N[Curated holdout labels]
  I --> O[Benchmark evaluation]
  N --> O
```

## Research results to date

The historical V11 experiment imported 300 Hindustani classical feature recordings across 30 raga classes from CompMusic HMD. On the 85-recording artist-disjoint test partition:

| Task | Baseline | Shrota experiment |
| --- | ---: | ---: |
| Raga top-1, supplied Sa | 64/85 (75.3%) pitch histogram | 77/85 (90.6%) melodic sequence |
| Raga top-3, supplied Sa | — | 84/85 (98.8%) |
| Automatic Sa within 50 cents modulo octave | 57/85 (67.1%) legacy | 70/85 (82.4%) joint + learned ranker |
| Raga top-1, automatic Sa | 52/85 (61.2%) legacy | 64/85 (75.3%) joint + learned ranker |

These are historical, closed-set diagnostic experiments, not an independent external-domain evaluation or claims of general accuracy. They use distinct benchmark feature clocks as described in the [research notebook](docs/development-history.md#observed-full-corpus-results). Corpus data, generated models and raw results are not shipped. The IndRaga adapter is implemented and tested with synthetic fixtures; access and real-corpus integration remain pending. There are no independently reviewed external-domain song gold labels yet.

See [research and reproduction](docs/research.md) for methods and commands.

### V16 (development)

A unified corpus audit now preserves task-specific label provenance and existing holdout partitions; Saraga feature retrieval/import is implemented without downloading music recordings. The enhanced V2 tonic ranker adds section-level and cadence evidence. On the corrected HMD partition, the joint estimator improved from 70/85 to 71/85 for tonic and from 64/85 to 65/85 for automatic-Sa raga top-1. The original HMD test set is repeatedly used for regression, not a new independent benchmark. See [V16 reproduction](docs/research.md#v16-unified-corpus-and-saraga-feature-integration) for limitations.

### V17 (development)

Local Saraga phrase learning recognizes annotated swara-pattern classes using artist-balanced pitch prototypes and symbolic sequence alignment. The artist-disjoint diagnostic yields 319/645 top-1 (49.5%) among supported patterns, versus 291/645 (45.1%) for histogram prototypes; only 645 of 2,447 eligible intervals are supported across folds. No acceptance gate meets the research target. Use the optional `--phrase-model` or stored-contour replay; no raga conclusions are changed. See [V17 reproduction](docs/research.md#v17--learned-saraga-melodic-phrase-recognition-research-pilot).

### V17.1–V17.3 (development)

The optional `--phrase-pipeline` provides learned boundary proposals, open-vocabulary swara decoding and restricted raga-conditioned sequence context. In artist-disjoint reference-boundary tests, the learned decoder reduces swara error from 62.9% (fixed stable-run baseline) to 54.8%; budget-matched boundary recall is slightly below the gap baseline. Raga context is exploratory, covers only eight multi-artist classes, and never overrides raga conclusions. See [reproduction and limitations](docs/research.md#v171v173--phrase-boundary-open-vocabulary-decoding-and-raga-context).

### V17.4–V18.1 (development)

Opt-in `--advanced` routes musical-framework evidence, separates melodic and harmonic tonal centers, adds a validation-selected HMD open-raga gate, and supplies research-only Saraga pitch rhythm and drum-transient meter hypotheses. The HMD gate accepted 49/85 known test recordings (48 correct) and 6/85 masked pseudo-unknowns; this is not a real external open-set benchmark. The pitch-only rhythm hybrid did not outperform the training tempo/count prior. See [V18 reproduction and limitations](docs/research.md#v174v181--framework-tonal-centers-open-raga-and-rhythmic-hierarchy).

## ShrotaAnnotator

An independent expert-review interface for local audio. Model predictions and documentary leads are hidden from reviewers. Audio and analysis report fingerprints must match, and labels are exported only through explicit curator selection.

```bash
cp benchmarks/song-review.example.json benchmarks/song-review.json
# Edit the queue to reference an exact local recording and its generated report.
shrota-annotator benchmarks/song-review.json \
  --audio-dir /path/to/audio --reviews benchmarks/independent-reviews
```

Open `http://127.0.0.1:8765`. See the [annotation guide](docs/annotation.md) for the workflow; local use only (not an authenticated public service).

## Documentation

- [Usage and CLI](docs/usage.md)
- [V30: short clips, more ragas and cycle counts](docs/v30-short-clips.md)
- [V25 and V29: joint Sa and raga ranking](docs/v25-joint-raga.md) (automatic-Sa raga top-1 79/85 on the reused HMD test fold)
- [Architecture and module map](docs/architecture.md)
- [Research methods and reproducibility](docs/research.md)
- [Data and licensing](docs/data-and-licensing.md)
- [ShrotaAnnotator](docs/annotation.md)
- [Roadmap](docs/roadmap.md)
- [Development history (V1–V15)](docs/development-history.md)
- [Contributing](CONTRIBUTING.md)

## Development

```bash
python -m unittest discover -v
python scripts/check_public_files.py
```

The test suite uses synthetic fixtures; optional model tests are skipped if dependencies are absent. CI runs the baseline suite and verifies a built wheel. Release artifacts are not published automatically.

## Citation and license

Please cite Shrota using [CITATION.cff](CITATION.cff) and separately cite original corpus and model creators. Original source code and the bundled synthetic pitch ranker are licensed under [Apache 2.0](LICENSE). Third-party datasets and weights remain subject to their own access terms. See [NOTICE](NOTICE).

### P0 independent review and percussion-aware data
See [the P0 benchmark protocol](docs/p0-benchmark.md) for cross-genre blind annotation, curator adjudication, leakage checks, evaluation and rights-gated percussion feature preparation. Diagnostic samples are not training or blind test data.

### V19 / V19.1 percussion cycle discovery

Use `--percussion-v19` for continuous six-band onset measurements and
percussion-derived pulse and cycle hypotheses, or run
`python -m shrota.percussion_v19 AUDIO -o REPORT.json` for rhythm-only analysis.
See [V19 percussion evidence](docs/v19-percussion.md) for sources, cache,
settings, validation and interpretation limits.

### V19.1a — joint rhythmic structure and analysis profiles
Use `--profile research-full` (requires local research models) or `--profile acoustic`
for multi-resolution pulse tracking, recurrence families, approximate sections,
parallel melodic/percussion/coarse harmonic evidence and recorded model fingerprints.
See [V19.1a protocol](docs/v191a-rhythm.md).

### V19.1b — local Saraga rhythm corpus
Use `python -m shrota.rhythm_corpus inventory` to audit local Saraga collections
and `prepare --allow-research-only` to extract continuous sam-aligned V19 features.
See [V19.1b integration and usage restrictions](docs/v191b-rhythm-corpus.md).

### V19.2 / V19.2a — supervised sam recognition

Train a local temporal CNN on one Saraga culture/source cohort and score exact sam events with validation-frozen thresholds. See the [training and evaluation protocol](docs/v192-sam.md). Model weights and data remain research-only; the default analyzer is unchanged.

### V19.2b / V19.3 — cycle-aware sam and named taal research

See the [cycle refinement and recording-level taal protocol](docs/v193-taal.md). These are opt-in research experiments, not confirmed analysis labels.

### V19.3a / V19.3b / V19.4 — P0 rhythm experiments

See the [hard-negative, learned cycle representation and joint inference protocol](docs/v194-joint-learning.md). All models and outputs are local research-only.

### V19.4a–V19.5 — continuous phase hypotheses and opt-in hybrid analysis

Use the [phase tracker and V19.5 profile protocol](docs/v195-phase-tracking.md). The profile requires a source-matched local, fingerprint-verified research bundle and explicit authorization; it adds parallel evidence without replacing the normal analyzer.


### V19.6–V21 — computational musicology evidence foundation

- [V19.6: independent rhythm benchmark](docs/v196-rhythm-benchmark.md)
- [V19.7: generalized raga evidence](docs/v197-raga.md)
- [V20: unified musical event timeline](docs/v20-events.md)
- [V21: musical evidence graph](docs/v21-graph.md)

Project all three interpretation layers onto an existing local analysis without
re-extraction:

```bash
.venv/bin/python -m shrota.musicology artifacts/analysis_araj_v195.json \
  -o artifacts/analysis_araj_v21-new.json
```

Use `--musicology` with the main audio-analysis CLI for opt-in generation
during a fresh analysis. These layers are hypotheses with provenance; the
normal analyzer remains unchanged. Lyrics, named instruments and causal
musical/poetic interpretation still require validated additional inputs.

### V22–V24 — evidence-grounded storytelling foundation

[Lyric alignment, local knowledge retrieval and evidence-grounded reasoning](docs/v22-v24-storytelling.md) add optional, exact-recording lyric timing imports and reviewable vocal-time proposals, source-attributed reference retrieval, and structured claims with report-local evidence pointers. The default analysis remains unchanged.

```bash
.venv/bin/python -m shrota.musicology artifacts/analysis_araj_v195.json \
  --storytelling -o artifacts/analysis_araj_v24.json
```

Add `--lyrics` for a private, exact-recording sidecar and `--knowledge` for authorized local reference cards. No automatic lyric transcription, verified history, poetic inference or causal interpretation is claimed.
