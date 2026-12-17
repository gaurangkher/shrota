# Architecture

The code remains a normal top-level Python package (`shrota/`), preserving existing `python -m shrota.*` commands and Python imports. Packaging explicitly includes the tiny synthetic pitch ranker and local annotation UI assets. The implementation is organized by module rather than changing import paths before the first public release.

| Layer | Modules | Responsibility |
| --- | --- | --- |
| Entry point | `__main__`, `__init__` | CLI, analysis orchestration, report |
| Extraction | `audio`, `separation`, `pretrained`, `neural`, `demucs_runner` | Decoding, separation, pitch and onsets |
| Melody | `melody`, `tonic`, `musical`, `grammar`, `raga_grammar`, `grammar_profiles`, `raga_catalog`, `ornaments`, `contour_dtw` | Sa/swaras, rules, phrase evidence, ornaments |
| Rhythm and arrangement | `rhythm`, `percussion`, `tabla`, `harmony`, `acoustic`, `evidence`, `p1` | Pulse, cycle evidence, acoustic proxies |
| Inference and reuse | `raga_model`, `tonic_model`, `temporal`, `cache`, `reanalysis`, `provenance` | Learned ranks, local windows, fingerprints, extraction caching |
| Research | `corpus`, `indraga`, `phrase_mining`, `references`, `reference_builder`, `train` | Data import, reference construction and model training |
| Evaluation | `evaluate`, `evaluate_p1`, `tonic_benchmark`, `grammar_benchmark`, `song_benchmark` | Synthetic and corpus evaluation |
| Annotation | `annotator`, `annotator_web/` | Local blind review and curated export |

The extraction clock and report schema are versioned independently of the software version. Research corpus manifests use recording identity and artist groups to avoid train/test leakage. Review manifests bind to exact audio SHA-256 and independent review evidence. Generated artifacts live outside the package.
