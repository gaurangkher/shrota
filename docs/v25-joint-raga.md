# V25: joint Sa and raga ranking

`shrota/raga_joint.py` ranks the Sa and the raga together from one pitch contour. The earlier path picked a Sa first and then classified the raga, so a wrong Sa usually gave a wrong raga. That caused 14 of its 20 errors on the HMD test fold. Thirteen of those 14 recordings were classified correctly once the reference Sa was supplied.

## Method

Each recording is scored under all 12 candidate Sa pitch classes. A single softmax covers every (Sa, raga) pair, so wrong Sa candidates act as negatives in training. The features are:

- delayed pitch surfaces: octave-folded joint histograms of the pitch now and 0.1, 0.3 and 0.7 s later
- the existing note-sequence features from `raga_model.py`
- the existing tonic features from `tonic_model.py`, and the singer's pitch range relative to the candidate Sa

The two melody feature groups are weighted equally. The tonic features and range are scored independently of the raga. Each training recording is used whole and as three equal excerpts.

## Results

HMD, artist-disjoint, no Sa supplied. The test fold has 85 recordings.

| Model | Fitted on | Raga top-1 | Raga top-3 | Sa within 50 cents | Raga, Sa supplied |
| --- | --- | ---: | ---: | ---: | ---: |
| V16 joint estimator | 142 train, settings chosen on validation | 65/85 (76.5%) | not reported | 71/85 | 79/85 |
| V25, first version | 142 train | 72/85 (84.7%) | 82/85 | 82/85 | 73/85 |
| V25, first version | 215 train + validation | 74/85 (87.1%) | 83/85 | 80/85 | 77/85 |
| V25 with excerpts (current code) | 215 train + validation | **76/85 (89.4%)** | 84/85 | 81/85 | 77/85 |

The target was above 90%, which needs 77/85. V25 is one recording short. The 95% Wilson interval for 76/85 is about 81% to 94%.

How to read these numbers:

- The test fold was scored twice for V25, once per version. Settings and the change between versions were chosen on train and validation recordings. Earlier project versions also used this fold, so it is not a blind test.
- Part of the gain over V16 comes from fitting on the validation recordings as well. The 72/85 row is the like-for-like training set.
- With the reference Sa supplied, V25 scores slightly below the V16 sequence model (77 against 79).
- Artist-disjoint cross-validation on the 215 development recordings gave 202/215 for the first version. The penalties were chosen on those same folds, so this is optimistic. Two harder random-artist splits gave 385/430 for the first version and 390/430 with excerpts.
- These are full classical vocal recordings from 30 known ragas. The numbers do not carry over to film music, fusion, unknown ragas or 60-second clips.

Of the nine remaining errors, six have the correct Sa. They fall in Bihag (5), Khamaj, Desh, Darbari Kanada and Malkauns. All five development recordings of Khamaj are by one artist. More artists for those ragas is the most direct next step.

## Use

```bash
python -m pip install -e '.[research]'   # scipy, for training only
python -m shrota.raga_joint train datasets/unified/hmd-raga-v16.json \
  --model models/raga-joint-hmd-v25.npz
python -m shrota.raga_joint benchmark datasets/unified/hmd-raga-v16.json \
  --model models/raga-joint-hmd-v25.npz -o models/raga-joint-hmd-v25-benchmark.json

shrota recording.mp3 --raga-joint-model models/raga-joint-hmd-v25.npz -o report.json
```

Training takes a few minutes. The test fold is refused for training, and the benchmark rejects any recording or artist seen in training. The result is added as `melody.joint_sa_raga`. Existing Sa, raga and rhythm fields stay as they are, and nothing is marked confirmed. Models stay local, like the other trained weights.

## Extra openly licensed data

`shrota.open_corpus` turns openly licensed audio into pitch features plus a manifest, and `raga_joint train --extra` adds those recordings to training. The importer needs `requirements-models.txt` for CREPE. The trainer refuses an extra recording if its artist is in the test fold, its raga is unknown, or its licence or Sa source is missing.

```bash
python -m shrota.open_corpus examples/rags-around-the-clock.csv \
  --audio /path/to/downloaded/mp3s -o datasets/rags-around-the-clock
python -m shrota.raga_joint train datasets/unified/hmd-raga-v16.json \
  --extra datasets/rags-around-the-clock/manifest.json --model models/raga-joint-new.npz
```

**Check on a new singer.** [Rāgs Around the Clock](https://doi.org/10.11647/OBP.0313) (CC BY-NC-SA 4.0) has khayal performances by Vijay Rajput, who is not in HMD. Before any retraining, V25 named the raga correctly in all 10 performances that fall in its 30 classes (9 ragas), with pitch from CREPE tiny on the full mix. This is one singer, so it does not establish 90% accuracy.

**Retraining.** Adding those 10 performances and the 9 Saraga recordings that HMD lacks did not help. The HMD test fold gave 75/85, against 76/85 without them. Development cross-validation was also flat (391/430 against 390/430). The extra set has one Bihag, one Desh and no Khamaj recording. V25 without extra data remains the recommended model. This was the third V25-family score on that fold.

**NCERT recordings.** NCERT's "Rag Ras Barse" teaching programmes are on Wikimedia Commons under CC BY 3.0, and 14 of them fall in the 30 classes (`examples/ncert-rag-ras-barse.csv`). They mix singing with narration. Before any training on them, V25 named 10 of 14 correctly and had the right raga in its top three for all 14. The misses were Desh (as Gaud Malhar), Khamaj (as Rageshri), Lalit (as Bilaskhani Todi) and Malkauns (as Jog). The last two also had the wrong Sa.

**Retraining with all 33.** Adding the NCERT recordings to the 19 above gave 76/85, the same as V25 without extra data, with Sa 82/85 against 81/85 and top-three raga 83/85 against 84/85. Development cross-validation was 392/430. The gain is too small to call real, so V25 stays the recommended model. This was the fourth V25-family score on that fold.

Sa for Rāgs Around the Clock is a model estimate (147.3 Hz) that agrees across tracks and with the tanpura, not a hand-made label. Models trained on it or on Saraga carry the non-commercial, share-alike terms. Sa for the NCERT recordings is also a model estimate, made with the raga known; most 90-second windows of each recording agree on it. The singers are not credited, so the index cannot rule out an artist who is also in HMD.
