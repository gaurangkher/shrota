# Roadmap

## Current (0.15.0 alpha)

- Local signal extraction, acoustic evidence, raga grammar and temporal hypotheses.
- HMD feature importer; raga and Sa model training and held-out evaluation.
- IndRaga local adapter tested on synthetic fixtures (actual access/import pending).
- ShrotaAnnotator MVP: blind recording-specific raga/Sa review, intervals and explicit export.

## Next

- [ ] Obtain authorized IndRaga data and verify upstream fields; expand raga classifier.
- [ ] Audit artist/recording identity across corpora before combined training.
- [ ] Build independently reviewed film, ghazal, fusion and classical benchmarks.
- [ ] Annotate phrase boundaries, pakad, swaras, ornaments, taal, sam and khali.
- [ ] Introduce independent multi-reviewer agreement and adjudication metrics.
- [ ] Improve calibrated abstention and temporal transition evaluation.
- [ ] Build rights-cleared training partitions separate from evaluation holdouts.
- [ ] Evaluate source separation and pitch tracking across production styles.
- [ ] Explore lyrical interpretation and poetry/music alignment with evidence and rights controls.

Prioritize reproducible measurements and independent annotation over claims of song-specific accuracy.

## V16 implementation in progress

- [x] Unified local corpus manager, exact fingerprint/MBID duplicate audit, explicit artist alias grouping, task-specific reference-label gates.
- [x] Saraga metadata, pitch, rhythmic and phrase importer; selective feature-only fetch and checksum verification.
- [x] Enhanced V2 tonic ranker, comparison on corrected HMD split, backward-compatible inference.
- [ ] Cross-corpus curator reconciliation of identities, labels and overlapping excerpts; independent tonic labels for Saraga.
- [ ] Independent blind domain evaluation and richer stem/drone evidence; 90% tonic accuracy remains a research target, not a verified result.

## V17 research pilot

- [x] Learn annotated Saraga swara-pattern classes with multi-artist support.
- [x] Compare histogram, ordered prototype and symbolic alignment using artist-disjoint oracle-boundary diagnostics.
- [x] Integrate exploratory phrase windows into Shrota and replay the existing Araj contour.
- [ ] Improve vocabulary coverage and selective acceptance; no gate currently meets the target.
- [ ] Evaluate learned phrase-boundary localization, cross-raga specificity and independently annotated fusion recordings.

## V17.1–V17.3 research pilots

- [x] Train and benchmark phrase-start/end detectors; compare at similar proposal budgets.
- [x] Train open-vocabulary swara decoder and report unseen phrase error rates.
- [x] Train raga-conditioned sequence distributions; evaluate oracle, decoded and end-to-end inputs.
- [x] Apply all three stages to the saved Araj contour; preserve original report fields.
- [ ] Improve budget-matched boundary recall and validate detection precision on densely annotated recordings.
- [ ] Reduce absolute swara sequence error and add ornament-aware decoding.
- [ ] Expand multi-artist raga and representative-pakad coverage before using phrase scores for identification.

## V17.4–V18.1 research pilots

- [x] Evidence-based musical-framework routing and separate harmony-aware tonal center hypotheses.
- [x] HMD open-raga prototype gate with validation-only selection and class-masked diagnostics.
- [x] Saraga pitch-event matra/cycle and sam-phase models with artist-disjoint baseline comparisons.
- [x] Independent drum-transient pulse hierarchy and exploratory meter grouping.
- [ ] Acquire independent real unknown-raga, cross-genre and Western meter evaluation.
- [ ] Rights-cleared percussion/onset features aligned to taal, matra, sam and downbeat annotations; pitch-only rhythm did not beat the training prior.

### V19 / V19.1

- Implemented continuous multiband percussion onsets and independent acoustic cycle hypotheses ([protocol](v19-percussion.md)).
- Next: V19.2 supervised sam detection once P0 training rights and independent gold gates are met.

### V19.1a

- Implemented [joint rhythm inference and analysis profiles](v191a-rhythm.md). No verified tempo unit, taal, or phase is selected; next V19.2 requires independent labels.

### V19.1b

- Implemented [local Saraga rhythm corpus integration](v191b-rhythm-corpus.md); pilot features generated for both native percussion and proxy cohorts. Full preparation and model fitting remain next steps.

### V19.2 / V19.2a

- Implemented [supervised sam detector and frozen event evaluation](v192-sam.md).
- Next: assess cohort-specific results against acoustic baselines and gather independent annotated recordings before default integration or named taal recognition.

### V19.2b / V19.3

- Implemented [cycle-constrained sam decoding and recording-level weak-label classification](v193-taal.md); retained unconstrained and prevalence comparators.
- Full cohort development tests do not justify production promotion. Next: hard-negative mining, longer-context cycle models, independently annotated section-level named taal data and jointly constrained decoding.

### V19.3a / V19.3b / V19.4

- Implemented [P0 hard-negative mining, acoustic attack/cycle representations and joint rhythm inference](v194-joint-learning.md).
- Oracle boundary count accuracy improved over majority; the joint decoder still fails to beat the selected sam detector on the previously inspected development split. Next focus: prospective annotated cycle tracking, faster/longer cycle coverage, transition-aware decoding and independent evaluation.

### V19.4a–V19.5

- Implemented [recording-wide phase tracking, adaptive period states, weak taal conditioning and opt-in hybrid profile](v195-phase-tracking.md).
- Development ablations show fixed-phase Hindustani improvement and modest Carnatic phase improvement, but validation-selected choices do not establish robust generalization. Next: new independent annotations and stronger phase/tempo supervision; retain default acoustic pipeline.
