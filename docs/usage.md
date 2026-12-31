# Usage

Run commands from the repository root after installing `python -m pip install -e .`. The equivalent to the `shrota` console script is `python -m shrota`. Use `shrota --help` for all options. FFmpeg must be on PATH. Outputs must not already exist; use distinct report names.

| Capability | Options |
| --- | --- |
| Separation | `--separation hpss` (default), `mix`, `demucs`, or `--stems DIR` |
| Melody | `--tracker auto`, `periodic`, `neural`, `crepe`; `--crepe-model full/tiny` |
| Tonic | `--sa HZ` for independently known Sa; `--tonic-strategy melody/joint`; `--tonic-ranker PATH` |
| Raga | `--raga-model PATH`, `--raga-joint-model PATH`, `--raga-catalog PATH`, `--references PATH` |
| Sections | `--window SECONDS`, `--temporal`, `--temporal-window SECONDS`, `--temporal-hop SECONDS` |
| Reuse evidence | `--cache-dir PATH`, or `--reassess` on a saved contour report |
| Output | `--contour` for frame-level pitch; `-o PATH` for new JSON file; default stdout |

Example using complete, locally trained models (see [research](research.md)):

```bash
shrota /path/to/recording.mp3 --raga-model models/raga-hmd-full.json \
  --tonic-ranker models/tonic-hmd-full.json --temporal --contour \
  --cache-dir .shrota-cache -o artifacts/recording.json

shrota artifacts/recording.json --reassess --reestimate-sa \
  --raga-model models/raga-hmd-full.json --tonic-ranker models/tonic-hmd-full.json \
  --temporal -o artifacts/reassessed.json
```

External stems must align from time zero and match mix duration within 50 ms. Required files: `vocals.wav`, `drums.wav`; optional `bass.wav`, `other.wav`. HPSS is a harmonic/percussive proxy, not vocal isolation. CREPE and Demucs require optional dependencies (`.[models]`) and can be slow. The baseline avoids pretrained downloads. Prefer trusted local files; use a separate review directory for rights-cleared recordings and do not commit them.

JSON reports include the source fingerprint, analysis quality, melody, rhythm, sections and optional temporal evidence. Scores are not calibrated probabilities of an exact raga. Distinguish unknown, ambiguous, compatible and supported hypotheses; check measured cues and independent expert annotations.
