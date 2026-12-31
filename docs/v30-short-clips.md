# V30: short clips, more ragas and cycle counts

This work targets the Paper 1 development pilot: 23 questions about ten 60-second Saraga excerpts, all by one artist. Ten ask for the raga, three for the taal and ten for the matras per cycle.

| Paper 1 questions | Earlier pilot run (v3) | V30 models |
| --- | ---: | ---: |
| Raga | 1/10 | 4/10 |
| Matras per cycle | 5/10 | 7/10 |
| Named taal | 1/3 | 3/3 |
| All | 7/23 (30%) | **14/23 (61%)** |

The V30 column scores each model's first choice against the pilot's accepted answers. It does not run the pilot's own harness, which abstains when its checks disagree. The excerpts were seen several times during development, and a prototype of each model was scored on them before the final one. Treat this as a development result, not a test.

**Why 90% is out of reach on this pilot.** It needs 21/23. Three of its ragas (Chandrakauns, Maajh Khamaj and Kalyan) have no training recording outside the pilot, so 20/23 is the most these models can get. One minute is also short: on development recordings of the original 30 ragas, 60-second clips get about 69% where whole recordings get about 95%.

## Paper 1 from whole recordings

`research/paper1/whole_recordings.py` asks the same 23 questions of the full performances. These scores are a separate set and do not compare with the 60-second ones.

| Paper 1 questions | 60-second excerpts | Whole recordings |
| --- | ---: | ---: |
| Raga | 4/10 | 6/10 |
| Matras per cycle | 7/10 | 7/10 |
| Named taal | 3/3 | 3/3 |
| All | 14/23 (61%) | **16/23 (70%)** |

The count is averaged over the windows of the annotated section that the question is about, so the annotated section limits choose which windows are used. The model itself does not see them. The same models are used, and none of the pilot recordings was in their training data. This is still a development result on familiar recordings by one artist.

What is missed:

- Chandrakauns, Maajh Khamaj and Kalyan, which have no training recording, and Ramdasi Malhar, which has one.
- One 7-matra section read as 14, and two 14-matra sections read as 16. A comparison of half-cycle and full-cycle repetition did not separate these counts. Training has two recordings with 7 matras and one with 8.

Reaching 21/23 needs new recordings of those ragas and more performances with 7, 8 and 14 matras and marked cycles.

## Raga model

`raga_joint train` changed in three ways:

- each recording also contributes five 60-second clips
- every raga has the same total weight, and so does every recording within a raga
- `--new-ragas` lets extra manifests add ragas

Artist-disjoint cross-validation on the HMD development recordings, 60-second clips:

| Training | Correct |
| --- | ---: |
| 30 ragas, no clips | 1393/2148 (65%) |
| 30 ragas, with clips | 1516/2148 (71%) |
| 61 ragas, with clips | 1495/2148 (70%) |
| 61 ragas, with clips, one split | 730/1074 (68%) |
| 61 ragas, with clips and balanced ragas, same split | 741/1074 (69%) |

These runs used a shared feature projection for speed. In the last pair, clips of added ragas that had another artist left for training rose from 9/40 to 14/40. Added ragas are therefore much weaker than the original 30, and most have a single recording.

The final model knows 86 ragas. It adds 37 Saraga recordings and 33 NCERT programmes (`examples/ncert-rag-ras-barse-more.csv`) to the data used for V29. On the reused HMD test fold it scores 79/85, the same as V29, with Sa 83/85. That was the sixth score for this model family on that fold. No recording by a test-fold artist, including the pilot's artist, was used for training.

```bash
python -m shrota.raga_joint train datasets/unified/hmd-raga-v16.json --new-ragas \
  --extra datasets/saraga-extra/manifest.json datasets/ncert-more/manifest.json --model models/raga-joint-hmd-v30.npz
```

## Cycle count model

`shrota/cycle_count.py` reads 60 seconds of six-band drum onsets from the V19.1b corpus. Each annotated training section becomes a template: its average onset pattern over one cycle. A new clip is compared with every template at many tempos and phases, and a small classifier turns the match scores into a count.

| Check | Matras per cycle | Tempo within 4% |
| --- | ---: | ---: |
| Leave one performer out, 108 training sections | 85/108 (79%) | 56/108 (52%) |
| Always answering 16, same sections | 65/108 (60%) | |
| Development-test fold | 9/10 | |
| Paper 1 pilot | 7/10 | 8/10 |

The earlier 60-second model got 47/107 while leaving out one recording at a time, which is an easier check. Counts with few examples remain weak: 14 matras gets 1/5, and 6, 7 and 8 get none of their four sections. The named taal is only the usual name for the count, so it cannot tell Teentaal from Tilwada.

```bash
python -m shrota.cycle_count train datasets/saraga-rhythm-hindustani-full \
  --performers datasets/saraga-v16-full/corpus/manifest.json --model models/cycle-count-v1.npz
python -m shrota.cycle_count benchmark datasets/saraga-rhythm-hindustani-full \
  --model models/cycle-count-v1.npz --split development_test
```

The model is a library and command-line tool for now. The main report does not use it.

Both models are trained on CC BY-NC-SA recordings, so they carry non-commercial, share-alike terms. Models and features stay local.
