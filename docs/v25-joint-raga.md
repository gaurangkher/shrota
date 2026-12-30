# V25 and V29: joint Sa and raga ranking

The current code trains V29 models, described [below](#v29-phrases-of-held-notes). V25 models still load.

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
| V25 with excerpts | 215 train + validation | 76/85 (89.4%) | 84/85 | 81/85 | 77/85 |
| V29 | 215 train + validation, 33 extra | **79/85 (92.9%)** | 83/85 | 83/85 | 78/85 |

The target was above 90%, which needs 77/85. V29 passes it. The 95% Wilson interval for 79/85 is about 85% to 97%, so the true rate may still be below 90%.

How to read these numbers:

- The test fold was scored twice for V25, once per version. Settings and the change between versions were chosen on train and validation recordings. Earlier project versions also used this fold, so it is not a blind test.
- Part of the gain over V16 comes from fitting on the validation recordings as well. The 72/85 row is the like-for-like training set.
- With the reference Sa supplied, V25 scores slightly below the V16 sequence model (77 against 79).
- Artist-disjoint cross-validation on the 215 development recordings gave 202/215 for the first version. The penalties were chosen on those same folds, so this is optimistic. Two harder random-artist splits gave 385/430 for the first version and 390/430 with excerpts.
- These are full classical vocal recordings from 30 known ragas. The numbers do not carry over to film music, fusion, unknown ragas or 60-second clips.

Of V25's nine errors, six have the correct Sa. They fall in Bihag (5), Khamaj, Desh, Darbari Kanada and Malkauns. All five development recordings of Khamaj are by one artist. More artists for those ragas is the most direct next step.

## V29: phrases of held notes

V29 adds two feature groups that describe how notes follow each other, because close ragas share most of their notes:

- three held notes in a row (each at least 0.16 s), skipping shorter ornamental notes
- pairs of notes two, three and four notes apart inside one phrase

It also weakens the effective penalty by scaling the V25 melody features by 1.8. The new groups are scaled by 1.6 and 1.0. These choices were made on the development recordings alone, over four random artist splits (860 predictions in total):

| Development cross-validation | Raga correct | Log loss |
| --- | ---: | ---: |
| V25 features | 783/860 (91.0%) | 1.00 |
| V25 features, weaker penalty only | 806/860 (93.7%) | 0.71 |
| V29 features | 810/860 (94.2%) | 0.54 |
| V29 features, refitted with the shipped code | 809/860 (94.1%) | 0.63 |
| V29 features plus the 33 extra recordings | **822/860 (95.6%)** | 0.41 |

Most of the gain in correct answers comes from the weaker penalty. The phrase features mainly raise the score given to the right raga. The first three rows clip the log loss, so compare the last two rows only with each other. All rows are optimistic because the settings were chosen on these splits.

**Singers never heard in training.** A V29 model fitted on HMD alone got 22 of 24 outside recordings right (Rāgs Around the Clock 10/10, NCERT 12/14), against 20 of 24 for V25. It newly got Desh, Khamaj and Lalit right, lost Gaud Malhar, and still missed Malkauns. V25's errors on these recordings were known before the features were designed. They were not used to choose settings.

**Test fold.** The final V29 model, with the 33 extra recordings, was scored on the HMD test fold once: 79/85. This was the fifth V25-family score on that fold. The remaining misses are Bihag (4), Darbari Kanada and Desh.

The extra recordings include CC BY-NC-SA material, so this model carries non-commercial, share-alike terms. Leave out `--extra` for a model fitted on HMD alone (CC BY 4.0). That version has no test-fold score.

## Use

```bash
python -m pip install -e '.[research]'   # scipy, for training only
python -m shrota.raga_joint train datasets/unified/hmd-raga-v16.json \
  --model models/raga-joint-hmd-v29.npz
python -m shrota.raga_joint benchmark datasets/unified/hmd-raga-v16.json \
  --model models/raga-joint-hmd-v29.npz -o models/raga-joint-hmd-v29-benchmark.json

shrota recording.mp3 --raga-joint-model models/raga-joint-hmd-v29.npz -o report.json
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

**Retraining V25.** Adding those 10 performances and the 9 Saraga recordings that HMD lacks did not help. The HMD test fold gave 75/85, against 76/85 without them. Development cross-validation was also flat (391/430 against 390/430). The extra set has one Bihag, one Desh and no Khamaj recording. This was the third V25-family score on that fold.

**NCERT recordings.** NCERT's "Rag Ras Barse" teaching programmes are on Wikimedia Commons under CC BY 3.0, and 14 of them fall in the 30 classes (`examples/ncert-rag-ras-barse.csv`). They mix singing with narration. Before any training on them, V25 named 10 of 14 correctly and had the right raga in its top three for all 14. The misses were Desh (as Gaud Malhar), Khamaj (as Rageshri), Lalit (as Bilaskhani Todi) and Malkauns (as Jog). The last two also had the wrong Sa.

**Retraining V25 with all 33.** Adding the NCERT recordings to the 19 above gave 76/85, the same as V25 without extra data, with Sa 82/85 against 81/85 and top-three raga 83/85 against 84/85. Development cross-validation was 392/430. The gain is too small to call real. The same recordings do help V29. This was the fourth V25-family score on that fold.

Sa for Rāgs Around the Clock is a model estimate (147.3 Hz) that agrees across tracks and with the tanpura, not a hand-made label. Models trained on it or on Saraga carry the non-commercial, share-alike terms. Sa for the NCERT recordings is also a model estimate, made with the raga known; most 90-second windows of each recording agree on it. The singers are not credited, so the index cannot rule out an artist who is also in HMD.
