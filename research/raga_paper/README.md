# Joint raga and tonic experiments

Scripts behind the raga and tonic paper. Run everything from the repository root. No data, weights or reports are stored in Git.

```bash
python -m pip install -e . -r research/raga_paper/requirements.txt  # the exact versions need Python 3.12 or later
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 1. Data

The main corpus is the feature release of the CompMusic raga dataset ([Zenodo 7278506](https://doi.org/10.5281/zenodo.7278506), CC BY 4.0, 3.6 GB).

```bash
python -m shrota.corpus --archive /path/to/downloaded.zip --all-ragas --allow-missing-validation --output datasets/hmd-full
python -m shrota.corpus_manager datasets/hmd-full/manifest.json --task raga -o datasets/unified/hmd-raga-v16.json
```

Without `--archive`, the importer fetches only the files it needs. Zenodo may refuse this when it limits request rates.

The 33 extra recordings are only needed for the rows marked "extra" below. See [the V29 notes](../../docs/v25-joint-raga.md#extra-openly-licensed-data) for their sources and import commands. The nine Saraga recordings are those in the 30 ragas that are not in the main corpus.

## 2. Experiments

```bash
S=research/raga_paper; M=datasets/unified/hmd-raga-v16.json
python $S/cache_features.py $M cache/joint                  # add --extra MANIFEST ... for the extra recordings
python $S/baselines.py cache/joint -o base.json
python $S/ablation.py cache/joint -o all.json --pool all --folds 10 --configs full "Sa first, then raga"
python $S/ablation.py cache/joint -o recording.json --pool all --folds 10 --group recording --configs full
python $S/ablation.py cache/joint -o ablation.json --seeds 0 1 2 3
python $S/compare.py cache/joint all.json base.json --pool all
python $S/compare.py cache/joint ablation.json base.json --pool development
python $S/fixed_sets.py cache/joint -o fixed.json           # needs the extra recordings

python -m pip install librosa==1.1.0                        # replaces NumPy with an older version
python $S/pitch_trackers.py examples/ncert-rag-ras-barse.csv cache/joint \
  --audio NCERT --crepe datasets/ncert --work cache/trackers

python $S/cache_theory.py $M cache/theory
python $S/theory_experiment.py cache/theory -o theory.json  # add --per-raga 2 or --train-clips for the other conditions
python $S/theory_summary.py cache/theory theory.json
```

Each command takes from under a minute to about ten minutes on four CPU cores. The caches need about 3 GB. The NCERT audio is linked from the `source_url` column of the index.

## 3. Expected results

Rerun on 31 December 2026 from a clean clone, with Python 3.13, NumPy 2.6.0 and SciPy 1.18.1. Every prediction by the joint and two-stage models and every baseline score matched the original run. The main corpus was downloaded again from Zenodo, and all 300 recordings, labels and splits matched. The pitch files for the 33 extra recordings were reused, not extracted again from audio.

| Result | Raga correct | Script |
| --- | ---: | --- |
| Joint model, all 300, unseen artists | 582/600 (97.0%) | `ablation.py --pool all` |
| Joint model, all 300, grouped by recording | 593/600 (98.8%) | `ablation.py --group recording` |
| Two-stage model, Sa unknown | 531/600 (88.5%) | `ablation.py --pool all` |
| Two-stage model, Sa given | 583/600 (97.2%) | `ablation.py --pool all` |
| Melody surfaces, Bhattacharyya | 556/600 (92.7%) | `baselines.py` |
| Melody surfaces, KL, leave one out, Sa given | 291/300 (97.0%) | `baselines.py` |
| Joint model, 215 development recordings | 811/860 (94.3%) | `ablation.py` |
| Same with the extra recordings (extra) | 825/860 (95.9%) | `ablation.py` |
| Final model, 85 test recordings (extra) | 79/85 (92.9%) | `fixed_sets.py` |
| Trained on HMD only, other sources (extra) | 22/24 (91.7%) | `fixed_sets.py` |
| Joint model, full recordings, five folds | 1164/1200 (97.0%) | `theory_experiment.py` |
| Joint model, two training recordings per raga | 1104/1200 (92.0%) | `theory_experiment.py --per-raga 2` |
| Trained on HMD only, 14 NCERT recordings, CREPE / pYIN / autocorrelation pitch | 12, 11, 12 of 14 | `pitch_trackers.py` |

The 85 test recordings were also consulted during development, so 79/85 is not a blind result.

## 4. Original model code

The current `raga_joint train` command also trains on 60-second clips, so it does not rebuild the final model of the paper. Commit `9ceb598` does. In that commit, `raga_joint train` followed by `raga_joint benchmark` gives 79/85 with the same answer for every recording.

The earlier joint model with excerpts scored 76/85 with its own code, commit `0a427dd`, which also repeats exactly. `fixed_sets.py` uses the current solver and gives 77/85 for that model. The solvers differ in numerical precision, which changes one recording.
