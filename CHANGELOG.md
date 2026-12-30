# Changelog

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
