# V19.1b — local Saraga rhythm corpus

Input: the user's authorized local extracted Saraga 1.5 collections (no network
downloads). Published dataset DOI [10.5281/zenodo.4301737](https://doi.org/10.5281/zenodo.4301737),
CC BY-NC-SA 4.0. Keep audio, annotations, features and model artifacts private,
use for authorized noncommercial research, and obtain any needed permission
before redistribution. Shrota's Apache-2.0 license does not grant rights to
third-party data or derived artifacts.

## Inventory and alignment

```bash
python -m shrota.rhythm_corpus inventory datasets/saraga-audio \
  --previous datasets/saraga-v16-full/corpus/manifest.json \
  -o datasets/saraga-rhythm-v191b-ready.json
```

Read each collection's file_paths.csv MBID inventory and match the native JSON
metadata rather than trusting filenames alone. Require a unique same-stem
mix (.mp3 or .mp3.mp3); retain source hashes, all known performers and session
IDs, recording-level named taal labels, and source annotation hashes. Compare
earlier pitch and annotation hashes wherever available. The audio itself is
hashed and decoded during preparation; durations must be compatible with
timestamps, and native drum channels within 50 ms of the mix length.
Co-distributed filenames and duration checks are not independent sub-frame
alignment validation.

The [published annotation formats](https://mtg.github.io/saraga/organization.html)
are distinct: Hindustani has six-column interval-level tempo/matra annotations,
whereas Carnatic has five-column recording-level akshara/beat tempo, cycle
interval, published count and subdivision. Preserve those fields separately.
Do not equate the Carnatic published count with a Hindustani matra count, or
a count with a named taal. A single -1 sam sentinel is treated as missing.
Exclude malformed rows and cycles intersecting overlapping tempo intervals.
Only consecutive individually annotated sam intervals within 30% of the
published local median cycle spacing supply supervised negative regions; gaps
are unknown. This is conservative filtering, not independent adjudication of
source label completeness.

All known performer and release/session IDs form connected split groups.
Optimize recording balance while keeping both traditions represented, where
possible, and audit leakage before preparation. Previous Saraga-trained
models have seen this corpus; call the third split **development_test**, not
blind_test. It is not suitable as a new independent test for the full research
profile. Only evaluate a newly trained model under a frozen group split and
audit earlier model pretraining exposure separately.

## Continuous percussion feature preparation

```bash
python -m shrota.rhythm_corpus prepare datasets/saraga-rhythm-v191b-ready.json \
  --source auto --limit 6 --allow-research-only \
  -o datasets/saraga-rhythm-v191b-next-pilot
```

Source choices:
- `auto`: use native Carnatic mridangam pair if present; otherwise HPSS proxy.
- `native`: native left/right mridangam recordings only; mix aligned length,
  average the recorded channels before V19 extraction.
- `hpss` / `mix`: explicitly designated proxies, not isolated drum stems.
- `demucs`: run existing local Demucs separation; resource-intensive.

Omit `--limit` for all eligible recordings. Use `--culture hindustani` or
`--culture carnatic` to filter the tradition. New preparation runs checkpoint
the manifest after every recording; rerun with `--resume` and identical settings
to reuse hash-verified outputs (also retries exclusions). Each output NPZ contains the
continuous six-band onset matrix at the V19 clock, sam targets (1 positive,
0 negative, -1 unknown), and exact reference timestamps. Guard 70 ms either
side of annotated cycle boundaries and align positives to the nearest
feature frame. The accompanying manifest lists source, label counts, split,
original annotation and audio hashes, and feature hash. Do not mix distinct
source types into one unqualified evaluation. No new audio file or separated
stem is persisted. Use new output directories unless deliberately resuming a
checkpoint. The initial pre-checkpoint pilot/full run manifests are valid feature
indices but cannot be resumed.

## Local integration audit

All 108 Hindustani and 249 Carnatic mix recordings were found; 168 Carnatic
recordings contain a pair of native mridangam tracks. 100 earlier pitch files
matched SHA-256 and 67 previously imported sama/tempo sidecar pairs matched.
191 recordings have eligible consecutive sam intervals (70 Hindustani,
121 Carnatic, including 54 native percussion pairs).

| Tradition | Train | Validation | Development test |
|---|---:|---:|---:|
| Hindustani | 54 | 10 | 6 |
| Carnatic | 85 | 16 | 20 |

The strict all-performer grouping leaves only one Hindustani training
component. These are engineering/development splits, not sufficient
independent accuracy evidence. Additional rights-cleared sources remain
necessary. The six-recording automatic-source pilot and six-recording native
pilot completed successfully. They share at least one recording; do not
combine them without MBID deduplication.

Training V19.2 is a separate task; no model has been fitted or redistributed.

The full eligible native mridangam cohort was also prepared locally:
54 recordings / 12.36 hours, 4,449,224 frames, 6,979 aligned positive sam
frames, 2,987,047 negative frames and 1,455,198 unknown frames. All 54
feature hashes and array shapes were verified. Split counts are 26/8/20
recordings and 3,478/1,136/2,365 positive sam labels. The native-only
training and validation subsets comprise one connected performer component
each, so metrics will have substantial group-level uncertainty. This native
Carnatic cohort does not substitute for labeled Hindustani tabla features.
