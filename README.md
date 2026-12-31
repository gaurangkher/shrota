# Shrota · श्रोता

[![CI](https://github.com/gaurangkher/shrota/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gaurangkher/shrota/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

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

## Research results

Raga accuracy on the 300 CompMusic Hindustani recordings (30 ragas), with the tonic unknown and no artist in both training and test:

| System | Correct |
| --- | ---: |
| Joint tonic and raga model | 582/600 (97.0%) |
| Melody surfaces, nearest neighbour (after Gulati et al. 2016) | 556/600 (92.7%) |
| Two-stage model with the same features | 531/600 (88.5%) |

Each recording is predicted twice, with different artist assignments. On the fixed 85-recording test set the final model names 79 ragas correctly and the best baseline 75, a difference that is not significant. That test set was also consulted during development, so it is not a blind evaluation. All results are closed-set: the model always answers with one of its 30 ragas.

The [scripts and expected results](research/raga_paper) repeat these numbers. Corpus data, trained weights and raw results are not shipped. See the [version notes](docs/version-notes.md) for earlier results and [research and reproduction](docs/research.md) for methods and commands.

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
- [Raga and tonic experiments: scripts and expected results](research/raga_paper)
- [Version notes (V11 and V16 to V24)](docs/version-notes.md)
- [V30: short clips, more ragas and cycle counts](docs/v30-short-clips.md)
- [V25 and V29: joint Sa and raga ranking](docs/v25-joint-raga.md) (automatic-Sa raga top-1 79/85 on the reused HMD test fold)
- [Architecture and module map](docs/architecture.md)
- [Research methods and reproducibility](docs/research.md)
- [Data and licensing](docs/data-and-licensing.md)
- [ShrotaAnnotator](docs/annotation.md)
- [Roadmap](docs/roadmap.md)
- [Development history (V1–V15)](docs/development-history.md)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md), [code of conduct](CODE_OF_CONDUCT.md) and [security](SECURITY.md)

## Development

```bash
python -m unittest discover -v
ruff check .
python scripts/check_public_files.py
```

The test suite uses synthetic fixtures; optional model tests are skipped if dependencies are absent. CI runs the baseline suite and verifies a built wheel. Release artifacts are not published automatically.

## Citation and license

Please cite Shrota using [CITATION.cff](CITATION.cff) and separately cite original corpus and model creators. Original source code and the bundled synthetic pitch ranker are licensed under [Apache 2.0](LICENSE). Third-party datasets and weights remain subject to their own access terms. See [NOTICE](NOTICE).
