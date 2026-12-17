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
