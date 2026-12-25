# Architecture

The code remains a normal top-level Python package (`shrota/`), preserving existing `python -m shrota.*` commands and Python imports. Packaging explicitly includes the tiny synthetic pitch ranker and local annotation UI assets. The implementation is organized by module rather than changing import paths before the first public release.

| Layer | Modules | Responsibility |
| --- | --- | --- |
| Entry point | `__main__`, `__init__` | CLI, analysis orchestration, report |
| Extraction | `audio`, `separation`, `pretrained`, `neural`, `demucs_runner` | Decoding, separation, pitch and onsets |
| Melody | `melody`, `tonic`, `musical`, `grammar`, `raga_grammar`, `grammar_profiles`, `raga_catalog`, `ornaments`, `contour_dtw` | Sa/swaras, rules, phrase evidence, ornaments |
| Rhythm and arrangement | `rhythm`, `percussion`, `tabla`, `harmony`, `acoustic`, `evidence`, `p1` | Pulse, cycle evidence, acoustic proxies |
| Inference and reuse | `raga_model`, `tonic_model`, `temporal`, `cache`, `reanalysis`, `provenance` | Learned ranks, local windows, fingerprints, extraction caching |
| Research | `corpus`, `corpus_manager`, `saraga`, `saraga_fetch`, `indraga`, `phrase_mining`, `references`, `reference_builder`, `train` | Data import, reference construction and model training |
| Evaluation | `evaluate`, `evaluate_p1`, `tonic_benchmark`, `grammar_benchmark`, `song_benchmark` | Synthetic and corpus evaluation |
| Annotation | `annotator`, `annotator_web/` | Local blind review and curated export |

The extraction clock and report schema are versioned independently of the software version. Research corpus manifests use recording identity and artist groups to avoid train/test leakage. Review manifests bind to exact audio SHA-256 and independent review evidence. Generated artifacts live outside the package.

### V17 learned phrase layer

`shrota/phrase_model.py` uses the native Saraga manifest's annotated phrase boundaries, normalized pitch features and swara labels. Artist-balanced phrase prototypes and monotonic symbolic alignment produce exploratory window-level matches. Leave-one-artist-out evaluation and nested margin selection account for vocabulary coverage and rejection. The layer is optional and attaches `melody.learned_phrases` without modifying Sa, existing raga hypotheses, or rhythm. Search boundaries and raga specificity remain unvalidated.

### V17.1–V17.3 staged phrase pipeline

The optional `shrota/phrase_pipeline.py` converts stored contour frames to a common clock, learns start/end boundary proposals, decodes stable Sa-relative swara runs without a phrase vocabulary, and scores artist-balanced raga-conditioned n-grams. Report evidence is under `melody.phrase_pipeline` and is unconfirmed, with explicit closed-set context and model hash. The pipeline can run alone on existing reports; existing V17 prototypes, Sa and raga models remain compatible and unchanged.

### V17.4–V18.1 advanced interpretation

`framework.py` routes according to evidence and separates melodic Sa from harmony-reranked key hypotheses. `open_raga.py` applies train-only HMD prototypes and a validation-calibrated class-mask gate with conservative runtime abstention. `rhythm_learning.py` learns Saraga pitch-event matra/cycle and phase proxies; `meter.py` tests isolated drum transient timing and pulse grouping independently. `advanced.py` attaches `advanced_analysis` without replacing existing results; reassessment clears stale advanced evidence before recomputation. Standalone saved-report replay needs no audio decoding.
