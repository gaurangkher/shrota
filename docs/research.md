# Research and reproducibility

Run from the repository root with `python -m pip install -e '.[research]'`. Corpus import needs network access (unless using a locally obtained archive) and sufficient disk space. Generated models are local JSON/NPZ files, not distributed. See [licensing](data-and-licensing.md).

## V11: HMD reproduction

The HMD feature dataset is distinct from its access-restricted audio counterpart. Import the full 30-class corpus, train recording-level raga and tonic baselines, and score held-out recordings:

```bash
python -m shrota.corpus --all-ragas --allow-missing-validation \
  --workers 4 --output datasets/hmd-full
# Alternative: --archive /path/to/authorized-feature-archive.zip
python -m shrota.raga_model datasets/hmd-full/manifest.json \
  --model models/raga-hmd-full.json --benchmark models/raga-hmd-full-benchmark.json
python -m shrota.tonic_model datasets/hmd-full/manifest.json \
  --model models/tonic-hmd-full.json --benchmark models/tonic-hmd-full-benchmark.json
python -m shrota.tonic_benchmark datasets/hmd-full/manifest.json \
  --model models/raga-hmd-full.json --tonic-ranker models/tonic-hmd-full.json \
  -o models/tonic-hmd-full-joint-benchmark.json
python -m shrota.phrase_mining datasets/hmd-full/manifest.json \
  -o models/raga-hmd-full-phrase-review.json
```

For an existing incomplete import, use matching settings plus `--resume`. For completed outputs, choose a fresh output name or preserve existing files; commands intentionally refuse overwrites. The original full partition was 145 train, 70 validation and 85 test, split by artist. Corpus-version or platform differences may affect reproduction. The 30-raga corpus is a closed-set evaluation with supplied tonic for the raga classifier. Automatic-Sa tests use independently provided reference tonic; estimated Sa is not gold. Quantitative results are recorded in [development history](development-history.md).

## V12: IndRaga adapter

Request and obtain authorized access through [IndRaga (Zenodo)](https://doi.org/10.5281/zenodo.19978345). The published dataset describes 526 recordings, 76 raga labels and 10 ms feature frames. The local adapter consumes F0 only; the real upstream file layout is not yet verified.

Prepare a normalized UTF-8 CSV `datasets/indraga-index.csv` with `id,raga,artist,feature,sa_hz,source_url`. Use consistent artist identity and the actual source label, path relative to the feature root, and verified tonic if available. Choose the actual F0 key after inspecting the authorized data, not by guessing. Example command (replace `rmvpe` with verified key):

```bash
shrota-indraga datasets/indraga-index.csv --features datasets/indraga-raw \
  --pitch-key rmvpe --output datasets/indraga-reference
python -m shrota.raga_model datasets/indraga-reference/manifest.json \
  --model models/raga-indraga.json --benchmark models/raga-indraga-benchmark.json
```

NPZ and numeric NPY are supported. Object dictionaries require `--trust-pickle` only for verified, trusted artifacts because pickle can execute arbitrary code. `--label-map` supplies reviewed spelling mappings. `--tonic-ranker` may estimate missing Sa for exploratory raga training; such estimates are not valid supervised tonic labels and are rejected by tonic training and benchmark code. Missing artists and rare classes are reported; class coverage may be less than 76. Keep HMD and IndRaga separate until overlap of artists and recordings is audited. No new model or accuracy claim has been made from IndRaga.

## Independent cross-domain evaluation

Use [ShrotaAnnotator](annotation.md) to capture blind musician reviews of exact recordings. Assess raga and tonic separately; preserve disputed labels, uncertainty, and abstentions. Keep training and holdout annotations distinct, and report domain-level coverage, test-set size and abstention rates. No benchmark should treat Shrota's own predictions as reference labels.

## V16: Unified corpus and Saraga feature integration

`python -m shrota.corpus_manager` audits local source manifests before creating a task-specific training view. It preserves source manifests, recording IDs, feature fingerprints and per-record source/license; detects exact normalized time/Hz duplicates and MusicBrainz recording IDs; normalizes artist spelling with an explicit alias map; and moves aliases to the highest existing holdout fold rather than moving holdout recordings into training. Source paths stay local. The audit is incomplete by design (`complete: false`) and cannot accidentally be used as a training manifest. It cannot guarantee identity resolution for different recordings, excerpts, artist aliases or feature clocks. Multi-corpus training requires a reviewed artist/recording crosswalk and explicit authorization for noncommercial data. For duplicates, annotation source links remain in the audit, rather than assuming their feature clocks agree.

The HMD source has `Kumar_Gandharv` (3 training records) and `Kumar_Gandharva` (validation records). V16 treats these as the same artist, retaining all 300 recordings, moving three records to validation and preserving the original 85 test records. The resulting 142/73/85 fold is a retrospective diagnostic, not a new blind test. Other aliases still need curator verification.

```bash
python -m shrota.corpus_manager datasets/hmd-full/manifest.json \
  --task tonic -o datasets/unified/hmd-tonic-v16.json
python -m shrota.corpus_manager datasets/hmd-full/manifest.json \
  --task raga -o datasets/unified/hmd-raga-v16.json
```

### Saraga Hindustani

See [Saraga's file formats](https://mtg.github.io/saraga/organization.html) and [release](https://doi.org/10.5281/zenodo.4301737). Use only the precomputed pitch features and supported metadata/annotations; the downloader never retrieves audio members. GitHub's pinned metadata snapshot contains no music recordings, just metadata, annotations, checksums and code/docs. Pitch is acquired as selected verified byte ranges from the Zenodo 1.5 archive; the full mixed audio archive is not downloaded. The upstream pitch MD5 is checked before conversion. The release uses CC BY-NC-SA 4.0; retain attribution and do not treat the feature corpus or learned artifacts as Apache-licensed. The project does not redistribute the data.

```bash
# Obtain the pinned annotation/metadata snapshot, not the audio ZIP.
curl -fL https://api.github.com/repos/MTG/saraga/zipball/bd103295689ad11a5ed19038b7469e91b5c3c124 \
  -o datasets/saraga-metadata-bd10329.zip
python -m shrota.saraga_fetch datasets/saraga-metadata-bd10329.zip \
  --output datasets/saraga-v16-pilot --limit 10 --workers 4
python -m shrota.saraga_fetch datasets/saraga-metadata-bd10329.zip \
  --output datasets/saraga-v16-full --all --reuse datasets/saraga-v16-pilot/raw --workers 6
python -m shrota.corpus_manager datasets/hmd-full/manifest.json \
  datasets/saraga-v16-full/corpus/manifest.json -o datasets/unified/hmd-saraga-v16-audit.json
```

If feature transfer is interrupted, use a new output directory with `--reuse <previous-output>/raw` (only checksum-matched files are reused). For locally acquired features, `python -m shrota.saraga INDEX.csv --features ROOT --output CORPUS` imports native timestamp/Hz tables and companion files; the prepared index has MBID, artist, pitch path and optional pipe-separated raga names, taal and laya. Missing/multiple lead artists are excluded unless one documented album artist is also explicitly credited in the recording. Metadata-only inventory still includes all 108 upstream recordings in its count, with exclusions recorded. Multi-raga labels remain multi-label, not conflated into a single label. `ctonic` is a derived value, never reference Sa; only a separately provided `reference_sa_hz` with independently documented `reference_method` can enter a supervised tonic view. For exploratory raga-only training, `--allow-derived-sa` admits explicitly derived/estimated input tonic values while preserving their provenance; it never changes the supervised tonic gate. Phrase flags 0/1/2 are retained; flag 0 found in real data is unmarked, not a raga-defining phrase. Tempo sentinel -1 means nonmetrical/unspecified rhythmic content, not negative BPM.

### V16 enhanced tonic ranker

The original model remains version 1. V2 adds 15-second section pitch distributions, top-pitch consensus, pitch-class recurrence, duration-weighted phrase-end and adjacent-return proxies. All candidate rotations are equivariant; the ranker supports both saved formats. Stem and accompaniment fusion remain in the joint estimator, and the new ranker is opt-in through `--tonic-ranker`. The new features are predominant pitch only, not direct drone or tabla measurements. A ranker-only margin criterion is selected on validation; it is not a calibrated probability or a joint-model acceptance gate. No decision threshold is tuned on test.

```bash
python -m shrota.tonic_model datasets/unified/hmd-tonic-v16.json \
  --model models/tonic-hmd-v16-baseline.json --benchmark models/tonic-hmd-v16-baseline-benchmark.json
python -m shrota.tonic_model datasets/unified/hmd-tonic-v16.json --feature-version 2 \
  --model models/tonic-hmd-v16.json --benchmark models/tonic-hmd-v16-benchmark.json
python -m shrota.raga_model datasets/unified/hmd-raga-v16.json \
  --model models/raga-hmd-v16.json --benchmark models/raga-hmd-v16-benchmark.json
python -m shrota.tonic_benchmark datasets/unified/hmd-tonic-v16.json \
  --model models/raga-hmd-v16.json --tonic-ranker models/tonic-hmd-v16.json \
  -o models/tonic-hmd-v16-joint-benchmark.json
```

#### Corrected HMD diagnostic results

| Metric (85 recordings) | V1 retrained | V2 |
| --- | ---: | ---: |
| Dedicated ranker pitch-class top-1 | 71/85 | 72/85 |
| Dedicated ranker pitch-class top-3 | 80/85 | 82/85 |
| Ranker + histogram fusion | 70/85 | 71/85 |
| Joint automatic Sa (within 50 cents, modulo octave) | 70/85 | 71/85 |
| Joint automatic-Sa raga | 64/85 | 65/85 |
| Supplied-Sa raga (same joint benchmark clock) | 79/85 | 79/85 |
| Validation-margin selected ranker (accepted/correct) | 81/70 | 79/69 |

This is a one-record improvement on the repeated diagnostic test, not a statistically established gain; V2 abstains more than V1. The original standalone sequence model retained 77/85 top-1 and 84/85 top-3 after correcting the alias. No new external or fusion-domain accuracy claim is justified. V16 reanalysis of the supplied local Nirmohiya and Madari reports retains the same respective Sa estimates (164.544 and 195.657 Hz); neither learned raga hypothesis is confirmed.

#### Observed Saraga import and cross-corpus audit

The pinned metadata snapshot describes 108 recordings; 100 had a single defensible artist grouping and were imported with checksum-verified predominant-pitch features. Eight are pending artist resolution. Parsed coverage among the imported recordings: 100 derived tonics, 64 sama, 46 phrase, 67 section and 67 tempo annotation sets. Three sama files and three phrase files contained invalid or undocumented values and were quarantined per field (the pitch files are still valid and the original annotations remain local). The combined audit retained 366 unique records (300 HMD + 100 Saraga − 34 exact recording-ID overlaps); two initially conflicting duplicate labels were the spelling variants Miyām̐ malhār and Miyan Malhar on identical recording IDs; an explicit alias normalizes them while retaining the original source labels. No remaining exact-identity conflicts were detected, but the cross-corpus artist and annotation review is still required before training. Ten normalized artist names occur in both corpora. The 100 Saraga records' derived Sa values are not independent reference labels. No combined model has been trained or claimed as an independent evaluation. The normalized audit is stored at `datasets/unified/hmd-saraga-v16-normalized-audit.json` and source manifests at `datasets/saraga-v16-full/corpus/manifest.json`. All paths are local and ignored by Git.

## V17 — learned Saraga melodic phrase recognition (research pilot)

V17 learns the exact **annotated swara-pattern vocabulary**, not a new raga classifier or a verified pakad detector. The native Saraga phrase timestamps and case-sensitive labels are used as supplied; invalid/undocumented symbols are excluded rather than inferred. Flags 0, 1 and 2 are all valid annotated phrases; flag 0 is not a negative label and flag 2 alone marks raga-representative annotations. The flag-2 subset is reported separately, not treated as unique to the recording's raga. Multi-raga recordings can contribute symbolic phrase labels because the model does not infer a single raga from them. Published Saraga tonic is derived, not independent gold.

Features combine octave-folded Sa-relative pitch distributions, phase-normalized ordered chroma, endpoints and consecutive voiced pitch-class changes. The model learns artist-balanced class centroids; a fixed symbolic monotonic alignment supplements prototype distance. No individual training trajectory is stored in its weights. Class support requires at least two training artists. No raw music recordings are obtained or generated. All local generated weights and data remain outside the public Git repository.

### Reproduce and use

```bash
python -m shrota.phrase_model datasets/saraga-v16-full/corpus/manifest.json \
  --model models/phrase-saraga-v17.json \
  --benchmark models/phrase-saraga-v17-benchmark.json \
  --allow-research-only

# Analyze only the stored contour, without changing Sa, raga, rhythm or other results.
python -m shrota.phrase_model artifacts/analysis_araj_v16_demucs.json \
  --apply-report --model models/phrase-saraga-v17.json \
  --allow-research-only -o artifacts/analysis_araj_v17_phrases.json

# For fresh local audio, add --phrase-model models/phrase-saraga-v17.json
# to the existing Shrota analysis command (opt-in local research model).
```

Use new output filenames when repeating these commands. Results appear in `melody.learned_phrases`; no raga ranking or confirmation is modified. A report without a usable contour and Sa yields insufficient evidence. The search uses overlapping 2-, 4-, and 6-second windows and is not a validated phrase-boundary detector. Candidate scores are distances (lower is better). The validation-selected margin can be null, meaning no windows are accepted; even accepted windows remain unconfirmed hypotheses.

### Observed local benchmark (artist-disjoint)

The 46 recordings contain 2,478 annotated intervals. Of these, 2,447 are eligible after excluding 22 for duration/pitch coverage and nine with unsupported symbolic labels, across nine normalized artists. 60 eligible intervals are flag-2 annotations. Leave-one-artist-out tests classify only classes with at least two artists in the training fold, yielding just 645 supported intervals; the final model trained on all nine artists has 76 cross-artist classes. Exact feature fingerprints and recording IDs are checked before fitting. Threshold selection is nested using the remaining artists; unknown classes count as incorrect for acceptance. The initial prototype and hybrid were developed iteratively on this corpus, so this is a diagnostic, not a fresh blind test.

| Oracle-boundary recognition | Top-1 (supported 645) | Top-3 (supported 645) |
| --- | ---: | ---: |
| Pitch-histogram learned prototype | 291/645 (45.1%) | 411/645 (63.7%) |
| Ordered-chroma prototype alone | 274/645 (42.5%) | 406/645 (62.9%) |
| Prototype + symbolic alignment | 319/645 (49.5%) | 463/645 (71.8%) |

Counting all 2,447 eligible intervals including unsupported classes, the hybrid correctly ranks 319 (13.0%) first and 463 (18.9%) within three. The flag-2 subset has only 12 supported intervals out of 60; six reach top-1 and nine top-3. Three nested inner validation folds selected a margin threshold of 0.6, but none accepted any examples from their outer held-out artists. The full cross-fit did not meet the 75% precision target with at least 20 accepted validation predictions, so deployment acceptance is disabled (zero of 2,447 accepted in the nested diagnostic; deployment margin null). This sparse vocabulary and limited independent artist support are the primary scientific blockers. The results do not measure boundary localization or prove raga recognition, even on classical recordings. They cannot establish fusion generalization. Saraga overlaps HMD; this model is not fused with the HMD classifier or used to claim a joint independent evaluation.

The saved Demucs/CREPE Araj report was augmented with 393 candidate windows; none accepted and the report's original fields were unchanged. Local results: `models/phrase-saraga-v17.json`, `models/phrase-saraga-v17-benchmark.json`, `artifacts/analysis_araj_v17_phrases.json`. The initial prototype benchmark is also preserved locally. Future work should learn phrase boundaries from independently reviewed annotations, extend artist coverage and vocabulary, score raga-representative phrases against competing ragas, and calibrate rejection on independent recordings before promoting results to confirmed evidence.

## V17.1–V17.3 — phrase boundary, open-vocabulary decoding and raga context

Implemented in `shrota/phrase_pipeline.py` as a separate opt-in Saraga-derived research model. It reuses the existing local feature corpus (no audio retrieval). The shared clock is 20 ms, with nearest measured pitch only and unvoiced frames retained. No pitch is interpolated into gaps. Training stores aggregate fitted weights, parameters and n-gram distributions, not individual training contours. The original V17 model remains unchanged.

- **V17.1**: two balanced ridge discriminants learn phrase-start and phrase-end evidence from local voicedness, pitch movement, stability and pitch reset. Positives come from annotated boundaries; negatives come only from annotated phrase interiors, not arbitrary unlabeled regions. The hybrid combines the pitch-gap baseline with learned scores; the operating thresholds match the baseline proposal budget using training recordings only. Inference pairs nonoverlapping start/end hypotheses subject to duration bounds.
- **V17.2**: open-vocabulary swara decoder folds measured stable pitch runs relative to Sa and learns minimum run duration, gap tolerance, pitch tolerance and short-excursion consolidation from annotated training phrases, minimizing macro-artist edit error. The 32 candidate parameter configurations are fixed during each fold; no phrase dictionary is required. This is a lightweight learned parameterized decoder, not a neural CTC system or a verified ornament transcription. Its output omits octave information and may omit fast notes.
- **V17.3**: artist-balanced unigram/bigram/trigram distributions score ordered swara patterns conditioned on a recording's single source raga label. Multi-raga recordings are excluded from raga supervision but retain their boundary/phrase annotations. Diagnostic folds allow one training artist and separately report the stronger two-artist support; deployment uses at least two training artists per raga. These are associations, not expert-verified unique pakads. Raga names are retained per source/explicit existing alias mappings, not equated by scale.

### Reproduction

```bash
python -m shrota.phrase_pipeline datasets/saraga-v16-full/corpus/manifest.json \
  --model models/phrase-pipeline-v173.json \
  --benchmark models/phrase-pipeline-v173-benchmark.json \
  --allow-research-only

python -m shrota.phrase_pipeline artifacts/analysis_araj_v17_phrases.json \
  --apply-report --model models/phrase-pipeline-v173.json \
  --allow-research-only -o artifacts/analysis_araj_v173.json
```

Use distinct new output filenames for subsequent reruns. Fresh audio analysis supports `--phrase-pipeline models/phrase-pipeline-v173.json`, optionally alongside the existing V17 `--phrase-model`. Replay keeps existing analysis fields byte-equivalent as JSON values, attaches only `melody.phrase_pipeline` with candidate intervals, decoded swara labels, raga-context scores and model hash. No inferred raga, Sa, rhythm or confirmation is overwritten. Closed-set context explicitly reports whether the existing top heuristic raga is represented; no new raga is selected.

### Observed artist-disjoint diagnostic

46 recordings, nine artists, 2,478 native annotated intervals, 2,447 usable symbolic phrases. Twenty-two phrases fail pitch coverage and nine contain unsupported symbolic labels. All three stages are fitted only on the other eight artists per held-out fold. These are iterative diagnostic experiments on the same Saraga corpus as V17, not a fresh independent benchmark.

**Boundary detection**: one-to-one point match within 250 ms; one-to-one interval match at IoU >= 0.5. Label coverage is sparse, so unmatched proposals may be valid unannotated phrases. These counts are not detection precision.

| Model | Interval proposals | Reference intervals matched | Start/end matches |
| --- | ---: | ---: | ---: |
| Pitch-gap baseline | 15,439 | 1,524/2,478 (61.5%) | 1,227 / 1,344 |
| Learned fixed threshold | 23,027 | 1,820/2,478 (73.4%) | 1,542 / 1,501 |
| Learned train-budget matched | 12,993 | 1,341/2,478 (54.1%) | 1,059 / 1,291 |
| Hybrid train-budget matched (deployment) | 14,816 | 1,483/2,478 (59.8%) | 1,202 / 1,346 |

The hybrid trades slightly lower reference interval recall for fewer within-phrase start/end proposals (401/407 compared to 535/536 baseline). The fixed threshold has higher recall but far more proposals. No overall boundary detection improvement has been established at comparable proposal budget. The deployed hybrid is experimental, with no claim of measured full-recording precision.

**Open vocabulary**: reference-boundary evaluation, swara error rate = (insertions + deletions + substitutions) / reference swaras. Insertions can make the rate exceed 100%.

| Decoder | Edits / 7,899 reference swaras | Exact phrases / 2,447 |
| --- | ---: | ---: |
| Fixed 60 ms min duration | 19,389 (245.5%) | 8 |
| Stable fixed 200 ms min duration | 4,970 (62.9%) | 215 (8.8%) |
| Learned decoder | 4,329 (54.8%) | 302 (12.3%) |

On 1,228 unseen phrase spellings (4,504 reference swaras), stable fixed scores 2,851 edits (63.3%) and 84 exact; learned scores 2,609 (57.9%) and 105 exact (8.6%). No closed-vocabulary restriction, but absolute accuracy remains limited. Model chosen by training-artist edit risk; deployment parameters 200 ms stable duration, 160 ms consolidation gap, 0.35-semitone tolerance, short-excursion consolidation enabled.

**Raga context**: 43 single-raga recordings, only 17 rankable known-raga recordings in the held-out folds. Three have at least two training artists. The deployed model covers eight labels with two or more artists.

| Input / model | Top-1 | Top-3 |
| --- | ---: | ---: |
| Annotated swaras / unigram | 11/17 | 14/17 |
| Annotated swaras / ordered n-grams | 12/17 | 13/17 |
| Decoded swaras / reference boundaries | 9/17 | 14/17 |
| End-to-end proposed boundaries + decoder | 10/17 | 13/17 |

End-to-end top-1 across all 43 is 10/43; only one of three stronger multi-artist examples is correct. For 59 flag-2 phrases with a single raga, annotated-symbol ranking identifies 2/17 rankable cases first and 9/17 in top three; decoded ranking identifies 2/16 first and 4/16 in top three. This verifies that phrase specificity remains weak; no confirmation or fusion with HMD rankings is enabled. Yaman is not separately included in the deployed eight-label vocabulary.

Araj replay: 55 start candidates, 65 end candidates, 37 paired interval hypotheses, 26 decoded phrase hypotheses (25 distinct symbolic patterns), zero confirmed. Existing Sa and Yaman hypothesis are preserved; Yaman is outside the new raga context model vocabulary. This is not independent validation against recording-level annotations. Local model/benchmark: `models/phrase-pipeline-v173.json`, `models/phrase-pipeline-v173-benchmark.json`; report: `artifacts/analysis_araj_v173.json`. Initial development benchmarks remain local.

Next: curate dense boundary annotations with negative examples, evaluate phrase detection precision and boundary timing independently, learn stronger blank/ornament-aware sequence decoding, obtain more artist coverage and characteristic phrase labels (especially closely related ragas), and test explicitly out-of-domain before using raga-context scores in the existing classifier.

## V17.4–V18.1 — framework, tonal centers, open raga and rhythmic hierarchy

The optional `advanced_analysis` layer is separate from existing evidence. It never overwrites the original Sa, raga hypotheses, rhythmic estimates, confirmation flags or phrase models. Stored-report replay does not re-extract audio.

### V17.4–V17.5: evidence routing and harmony-aware tonic

`shrota/framework.py` routes based on recurring accepted triad diversity, coverage, key template fit, stable melody and annotated-pattern compatibility. The routes `harmonic`, `indian_classical`, `fusion`, `unresolved` specify which interpretive framework to prioritize, not confirmed genres. A user may override the route. There is no balanced cross-genre labeled training corpus, so this is a heuristic router rather than a supervised classifier. Triad-based harmonic-key reranking weights the existing key template score (0.55), duration-proxy tonic-triad occupancy (0.25) and diatonic triad occupancy (0.20) among accepted one-second windows. It keeps the independent melodic Sa and harmonic tonic visible, including their semitone relationship and alternative tonic/scale evidence. No measured independent key or tonic accuracy improvement is claimed. The original user-supplied Sa is never silently replaced.

### V17.6: open-raga selection

`shrota/open_raga.py` builds artist-balanced class centroids from HMD supplied-reference-Sa training records only. Corrected V16 folds: 142 train, 73 validation, 85 test, 30 classes. The validation set determines distance and runner-up margin thresholds, targeting at least 85% precision on accepted known examples, at least 15 accepted validation examples and at most 10% acceptance of class-masked pseudo-unknowns. Masking a class removes its independent prototype from consideration and does not change other prototypes. These are **simulated** unknown classes, not a real external unknown-raga dataset.

| Prototype gate diagnostic | Validation | Repeated HMD test |
| --- | ---: | ---: |
| Known top-1 before gate | 64/73 | 72/85 |
| Known accepted | 43/73 | 49/85 |
| Correct accepted | 42/43 | 48/49 |
| Masked pseudo-unknown accepted | 7/73 | 6/85 |

The test has been used repeatedly; this does not establish real-world open-set accuracy. Runtime is more conservative than the measured prototype gate: it also abstains on harmonic/unresolved routes, competing centers, sparse evidence, learned-model disagreement, or absent distinctive phrase support. Those additional rules are not independently benchmarked. Output is never a confirmation.

### V18: Saraga learned pitch rhythm

`shrota/rhythm_learning.py` uses a 20 ms pitch-event proxy (voicing changes and pitch movement), not percussion onsets. The available feature-only Saraga corpus contains 128 labeled metrical intervals across 64 recordings and ten artists (65 unspecified/nonmetrical intervals excluded). One central window up to 240 s per interval is used in leave-one-artist-out validation; no artist contributes to the training fold that evaluates their recordings. Integer candidate rates 10–300 matras/minute and cycle counts 6,7,8,10,12,14,16 are scored with local autocorrelation, cycle recurrence, balanced ridge weights and an artist-balanced training tempo/count prior. The fixed hybrid weights were developed iteratively on this corpus, not a new blind test.

| Pitch-only validation | Tempo within 10% | Count correct | Joint correct |
| --- | ---: | ---: | ---: |
| Autocorrelation + training majority count | 18/128 | 70/128 | 10/128 |
| Learned ridge alone | 6/128 | 70/128 | 0/128 |
| Training tempo/count prior alone | 29/128 | 70/128 | 22/128 |
| Hybrid | 28/128 | 70/128 | 21/128 |

Hybrid joint top-5 is 48/128, but the prior-only model is slightly better at top-1. This is **not evidence of learned acoustic rhythm superiority**. The 16-matra class dominates (70/128). Laya is only a conventional rate-band hypothesis conditional on the candidate matra, not independently trained.

For 119 windows with regularly spaced annotated sam, the train-artist mean phase template folded onto a **supplied oracle cycle period** matches 934/4,244 reference events within 250 ms, versus 492/4,244 for a window-origin grid. End-to-end estimated-period proposals match 510/4,244 with 6,262 proposals. This is insufficient for dependable sam identification. At inference, the 60-second windows are shorter than many training windows. Candidate phase is not confirmed sam and named taal examples are non-exhaustive compatible counts, never a selected theka. The layer is de-prioritized for harmonic-only routing and does not select matra, taal or sam.

### V18.1: pulse hierarchy and meter

`shrota/meter.py` ranks the existing measured pulse candidates using their autocorrelation and circular concentration of isolated drum transient timestamps. It compares beat-density grouping over 2, 3, 4 and 6 pulses with leave-cycle-out recurrence, retains related pulse levels and arbitrary phase, and refuses to declare time signature/downbeat. Stroke timestamps are generic drum transient candidates, not verified tabla bols or amplitudes. No Western meter annotated corpus is available, so this is an uncalibrated heuristic with numeric-fixture regression tests. The advanced display leaves laya unset on harmonic routing and does not apply the previous moderate-rate counting prior to Western meter. Legacy analysis fields are preserved.

### Commands and local results

```bash
python -m shrota.open_raga datasets/unified/hmd-raga-v16.json \
  --model models/raga-open-v176.json --benchmark models/raga-open-v176-benchmark.json
python -m shrota.rhythm_learning datasets/saraga-v16-full/corpus/manifest.json \
  --model models/rhythm-saraga-v18.json --benchmark models/rhythm-saraga-v18-benchmark.json \
  --allow-research-only

python -m shrota.advanced artifacts/analysis_v173.json \
  --open-raga-model models/raga-open-v176.json --rhythm-model models/rhythm-saraga-v18.json \
  --allow-research-only -o artifacts/analysis_tere_ishk_mein_v181.json

python -m shrota.advanced artifacts/analysis_araj_v173.json \
  --open-raga-model models/raga-open-v176.json --rhythm-model models/rhythm-saraga-v18.json \
  --allow-research-only -o artifacts/analysis_araj_v181.json
```

For subsequent runs use new output paths. For fresh audio add `--advanced --open-raga-model models/raga-open-v176.json --rhythm-model models/rhythm-saraga-v18.json` to the existing CLI. `--framework fusion` (or indian_classical/harmonic) overrides automatic routing. Both model flags are opt-in; the Saraga rhythm model is research only.

Observed local replays: Araj routes to raga-oriented analysis (`indian_classical` evidence route, not verified genre); centers agree at D; prototype Yaman Kalyan passes the numeric gate, but absence of distinctive phrase evidence blocks confirmation/selection. Five local pitch-rhythm windows produce exploratory 16-matra hypotheses dominated by the training prior, not confirmed taal. Tere Ishk Mein routes harmonic: melodic F preserved; B-flat minor ranked harmonic key, candidate B-flat frequency 116.541 Hz, seven-semitone relation. The key score margin grows from 0.0116 raw to 0.0784 after triad-context rerank, not a calibrated confidence. Open ragas abstain due to framework, center disagreement, numeric gate and absent distinctive phrases. Drum timing ranks 70.5 and 141 BPM nearly tied, with low phase concentration; four-pulse grouping is exploratory, not confirmed 4/4. Harmonic route does not run learned pitch-taal inference. Both replay reports exactly preserve all original JSON values outside the new advanced field.

The next step for rhythm is to secure rights-cleared, aligned percussion/onset features and annotated musical meter/taal/downbeats. Without these there is no basis to claim improved real-world taal or meter recognition. Build independently curated film/fusion/classical evaluation before enabling automatic confirmation.
