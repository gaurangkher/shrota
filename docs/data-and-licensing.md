# Data, dependencies and licensing

Shrota's original code and synthetic feature ranker are Apache-2.0. That does not extend to third-party audio, features, model weights or annotations. Obtain data through their original distribution channels and comply with access conditions. No recording or third-party corpus is part of the repository.

| Source | Use | Terms and attribution |
| --- | --- | --- |
| [CompMusic Indian Art Music Raga Recognition Dataset (features)](https://doi.org/10.5281/zenodo.7278506) | HMD pitch and tonic features | CC BY 4.0 feature release; cite Gulati, Serrà, Ganguli, Sentürk and Serra. Audio is a separate restricted release ([DOI](https://doi.org/10.5281/zenodo.7278511)). |
| [IndRaga](https://doi.org/10.5281/zenodo.19978345) | Planned expanded raga corpus | Akshay Gaikwad and Rushikesh K. Joshi; described as CC BY 4.0 features; access request required. Verify actual conditions before use or redistribution. |
| [Demucs](https://github.com/facebookresearch/demucs) | Optional source separation | Upstream software and model terms apply. |
| [torchcrepe](https://github.com/maxrmorrison/torchcrepe) | Optional F0 tracking | Upstream software and model terms apply. |
| [FFmpeg](https://ffmpeg.org/legal.html) | Local audio decoding | External executable; its build/license terms apply. |

Do not commit audio, source datasets, reports with recording fingerprints, individual reviewer data or corpus-trained weights. Generated model artifacts are local until their redistribution rights and provenance are reviewed. Pedagogical grammar references are recorded in `shrota/grammar_profiles.py`; Shrota's matching rules are not expert-verified transcription or definitive raga definitions. Cite original sources when using or modifying research data. See `NOTICE` for scope of the software license.

Saraga Hindustani ([release DOI](https://doi.org/10.5281/zenodo.4301737), [format reference](https://mtg.github.io/saraga/organization.html)): CC BY-NC-SA 4.0 research data. Cite Srinivasamurthy, Gulati, Caro and Serra (2021), *Saraga: Open Datasets for Research on Indian Art Music*. V16 imports precomputed F0 and annotation files only; no audio download or redistribution. Keep these files, derived models and reports local until their applicable licensing obligations are reviewed.

### V17 Saraga phrase model

Saraga-derived phrase weights and reports are local research artifacts, marked CC BY-NC-SA 4.0 with source DOI and manifest hash; they are not Apache-2.0 code or commercially cleared models. Train/replay with explicit `--allow-research-only`; fresh audio analysis can opt in with `--phrase-model`. Do not commit or redistribute generated weights, annotated feature data or reports. No audio was downloaded for training.

V17.1–V17.3 pipeline weights and outputs are likewise local Saraga CC BY-NC-SA 4.0 research artifacts. Train/replay with `--allow-research-only` and opt in on fresh local audio with `--phrase-pipeline`. Do not commit generated weights or analyses; the Apache-2.0 repository license applies to original code, not source data or derivative research models.

V17.6 open-raga weights are derived from documented HMD CC BY 4.0 features; V18 rhythm weights from Saraga CC BY-NC-SA 4.0 are research-only. Both are local generated artifacts with manifest hashes, excluded from Git. The rhythm training uses only previously retrieved pitch features and annotations, not recordings or percussion audio.
