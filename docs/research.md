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
