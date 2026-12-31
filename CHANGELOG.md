# Changelog

## Unreleased

- Pinned the versions used for the raga and tonic experiments (`research/raga_paper/requirements.txt`).
- Moved the per-version notes from the README to `docs/version-notes.md` and updated the README results.
- Added a code of conduct, linting in CI and a start-up test for the raga and tonic scripts. Removed unused imports and variables. Analysis results are unchanged.

## V30 — short clips, more ragas and cycle counts

- Joint raga training now adds 60-second clips, balances ragas and can add new ragas (`--new-ragas`). A model with 86 ragas keeps 79/85 on the reused HMD test fold.
- Added `shrota-cycle-count`, which estimates matras per cycle from 60 seconds of drum onsets: 85/108 sections with the performer held out. The Paper 1 pilot rises from 7/23 to 14/23.
- Added a whole-recording version of the Paper 1 questions (`research/paper1/whole_recordings.py`): 16/23, kept separate from the 60-second scores.
- `shrota.cycle_count.timeline` follows the count through a recording.

## V29 — phrases of held notes

- The joint Sa and raga model now also uses phrases of held notes and a weaker penalty. With 33 extra openly licensed recordings, automatic-Sa raga top-1 on the reused HMD test fold is 79/85, up from 76/85. V25 models still load.

## V25 — joint Sa and raga ranking

- Added an opt-in learned model that ranks Sa and raga together (`--raga-joint-model`, `shrota-raga-joint`). Automatic-Sa raga top-1 on the reused HMD test fold is 76/85, up from 65/85. Existing report fields are unchanged.
- Added `shrota-open-corpus` and `raga_joint train --extra` for openly licensed recordings. Adding 33 extra recordings did not improve the V25 test score.

## V19.6 / V19.7 / V20 / V21 — computational musicology evidence foundation

- Added frozen exact-rendition independent rhythm benchmark, exposure audit, fixed acoustic and learned comparisons, source/bundle/domain slices, and context annotation fields. No independent gold currently available.
- Added conservative raga relationship synthesis with source-linked support, contradiction, ambiguity, related-candidate and temporal evidence.
- Added timestamped typed musical evidence events and a deterministic evidence graph linking temporal and source-backed hypotheses without claiming causality, verified lyrics, instrument identity, or confirmed raga/taal.
- Added opt-in --musicology and standalone saved-report projection; existing analyzer remains unchanged by default.

## V19.4a–V19.5 — continuous rhythm phase research

- Added sparse recording-wide Viterbi tracking with fixed and adaptive log-period states, a training-only duration prior, observed peak anchors, skipped-cycle abstention and background restarts.
- Added weak taal-conditioned period support, smoothed native count hypotheses, sustained tempo/counting-change hypotheses and validation-selected stage ablations.
- Added checksummed research bundles and an explicit V19.5 profile that preserves existing heuristic output, gates by percussion source and requires research-only opt-in. No default engine promotion.

## V19.3a / V19.3b / V19.4 — P0 rhythm learning experiments

- Added training-only hard-negative sam fine-tuning with a reference exclusion collar and validation-gated choice of parent or refined model.
- Added learned attack-patch PCA embeddings and supervised phase-normalized cycle-count representations, with oracle-boundary metrics clearly separated from end-to-end performance.
- Added joint sam/cycle-count/native-rate hypotheses with weak recording-level taal association, validation-selected acoustic/structural weighting, and boundary-pair and count evaluation. No default engine promotion.

## V19.2b / V19.3 — cycle-constrained sam and recording-level taal learning

- Added label-blind windowed phase-folded sam peak decoding with a training-only interval prior, validation-selected parameters, and unconstrained fallback comparison.
- Added culture/source-specific weak multi-label taal classifiers, acoustic-only descriptors, minimum class support, validation-only thresholds, abstention, and two prevalence baselines. No named taal transition or default-engine promotion.

## V19.2 / V19.2a — supervised sam detector and event evaluation

- Added opt-in temporal CNN training on V19.1b local percussion features, unknown-label masking, validation-only threshold selection and frozen development-test evaluation.
- Added one-to-one event metrics at 70/250 ms, acoustic accent and V19 grid proxy comparators, cohort-specific provenance checks and research-only checkpoints. No default engine promotion.

## V19.1b — local Saraga rhythm corpus

- Added native MBID matching, annotation format validation, all-performer/session split isolation and sam-aligned continuous onset feature preparation for locally authorized Saraga recordings.
- Distinguish native mridangam, Demucs and acoustic proxy cohorts; exclude unannotated gaps from negative labels. Saraga development splits are not independent blind benchmarks.

## V19.1a — joint rhythmic structure

- Added direct recurrence ratios, short-window adaptive pulse tracking, candidate-family segmentation and explicit uncertain transition intervals.
- Added parallel pitch-event and coarse harmony corroboration, opt-in ungated research-only pitch rhythm hypotheses, and P0 joint period metrics.
- Added explicit acoustic and research-full profiles with model fingerprints and missing-model checks; preserved original V19 evidence and reconciled quality status.

## V19 / V19.1 — continuous percussion and independent cycles

- Added opt-in six-band continuous onset extraction, rhythm-only CLI, and overlapping percussion-derived pulse/cycle hypotheses with divisor rejection and explicit phase ambiguity.
- Preserved source provenance and cache isolation; P0 cycle period metrics distinguish isolated drums and proxies. No confirmed taal or sam is inferred.

## P0 — independent benchmark and percussion data

- Added cross-genre review labels, complete-event annotations, two-reviewer curator export, split isolation, and diagnostic versus blind evaluation.
- Added rights-gated isolated-percussion feature preparation with unknown/negative/positive event targets and explicit unmatched-reference counts. No trained model or independent gold is claimed.

## 0.15.0 — initial public-ready alpha

- Local audio analysis CLI, programmatic API and JSON evidence reports.
- Joint tonic estimation, grammar and learned raga ranking, temporal hypotheses, content-addressed extraction cache.
- HMD corpus importer, train/evaluation tools and IndRaga adapter (real data pending access).
- ShrotaAnnotator local review queue with recording SHA-256 and explicit curated export.
- Python packaging, CI, research documentation, Apache-2.0 licensing and citation metadata.
- Consolidated pre-publication reports in ignored `artifacts/reports/`; preserved generated corpora, models and review data locally.

See [development history](docs/development-history.md) for the detailed experimental progression before this release. This version label is a proposed initial software release, not a published package or validated production milestone.

## Unreleased — V16

- Unified corpus audit and task-specific views with artist alias normalization and holdout preservation.
- Saraga feature-only importer and pinned metadata/checksum-based selective retrieval.
- Enhanced tonic ranker V2 with section consistency and cadence proxies; V1 models remain supported.

## Unreleased — V17

- Local research-only Saraga phrase vocabulary learning, artist-balanced prototypes, ordered symbolic alignment, and nested artist-disjoint rejection diagnostics.
- Opt-in phrase hypotheses on new audio or stored contours; no changes to tonic or raga rankings. Exploratory results remain unconfirmed.

## Unreleased — V17.1–V17.3

- Learned phrase boundary proposals with train-only proposal budget matching.
- Open-vocabulary, supervised parameter-tuned swara decoding; separate unseen-pattern edit diagnostics.
- Artist-balanced raga-conditioned n-gram context with explicit limited class coverage; standalone stored-contour replay and opt-in CLI.

## Unreleased — V17.4–V18.1

- Evidence-based framework routing, chord-context key reranking and separate harmonic/melodic center hypotheses.
- HMD open-raga prototype gate calibrated using validation-only class masking; conservative runtime abstention.
- Saraga pitch-event rhythm training and artist-disjoint comparisons; unconfirmed phase and cycle hypotheses only.
- Western drum-transient pulse and meter grouping; saved report replay and opt-in advanced CLI.

## Unreleased — V19.6–V24

- Independent rhythm evaluation protocol, generalized raga evidence, unified event timeline, and bounded evidence graph.
- Opt-in lyric timing sidecar imports, vocal-proxy timing proposals, and reviewed-only lyric graph relations.
- Local attributed musicology reference retrieval and deterministic evidence-pointer-backed claims; explicit abstention and research limitations.
