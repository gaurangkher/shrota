# P0 — Independent cross-genre benchmark and percussion corpus

P0 builds **two distinct data products**: recording-specific cross-genre gold evaluations and a rights-gated isolated-percussion training corpus. Existing model outputs are not annotations. No dataset or recording is downloaded by these commands.

## Local diagnostic pilot

The private manifest `benchmarks/p0-local.json` registers Araj, Tere Ishq Mein, Nirmohiya and Madari. Only exact fingerprints are accepted. Three match and contain 3,662 isolated-drum transient feature rows; Madari is blocked by rendition mismatch. None are independent gold or training examples. The first three remain diagnostic even if independently reviewed later: they have already informed development. The private feature output lives under `artifacts/p0-percussion/`; never commit individual recording features, annotations, or audio.

## Build a genuinely held-out benchmark

Start from `benchmarks/p0-benchmark.example.json` and add previously unseen, locally authorized recordings; use a separate manifest or append them to the local one. Initial pilot target (not claimed data):

| Stratum | Held-out recordings | Coverage goal |
|---|---:|---|
| Hindustani classical | 20 | multiple artists, ragas, taals, unmetered alap |
| Carnatic classical | 10 | independent melodic and rhythmic labels |
| Ghazal | 10 | raga applicability, phrasing, mixed accompaniment |
| Folk | 10 | regional rhythms, ambiguous tonic |
| Film/series | 15 | raga-inspired vs non-raga, changing rhythms |
| Fusion | 15 | simultaneous harmonic/melodic centers |
| Western | 20 | keys, meter, explicit non-raga negatives |

Use at least three independent artist/session groups per stratum where possible. Group related artists, renditions, sessions and near-duplicates together; manually audit overlap with HMD, Saraga, and all prior development/training recordings before declaring `development_exposed: false`. The code rejects identical recording hashes and group IDs across splits; it cannot automatically identify alternate edits or artists. Freeze the blind manifest, model versions, thresholds, and evaluation protocol before scoring. Report per-domain results and denominators; this pilot is not necessarily large enough for publication-grade inference.

## Run annotation locally

Generate a Shrota report for each exact file before queueing it. The report is hidden from reviewers. Keep reviewers separate from development and each other. Only give reviewers the localhost UI, not predictions or documentary leads.

```bash
.venv/bin/python -m shrota.annotator benchmarks/p0-local.json \
  --audio-dir "$HOME/Downloads" --reviews benchmarks/p0-reviews
```

Open http://127.0.0.1:8765. The page supports Sa, raga labels and segments, explicit raga applicability, framework, harmonic key, and rhythm segments including taal/cycle count, meter, tempo and event timestamps. The reviewer must attest independent listening. Mark complete event coverage **only** if every reference event in that half-open segment is listed. An empty complete list denotes a verified absence, while a missing event list means not assessed. Capture at playhead, refine timestamps manually, and leave uncertain fields blank. Reviewer IDs must identify independent people, not different aliases of one person. Previously exposed reviewers cannot claim blindness.

Curator selection file (private JSON): key is the song ID; `reviewers` lists two different saved review IDs; `curator` is a third person; `rationale` explains selection; `annotation` is the agreed final object. Every final field must appear in both independent reviews. Differences or curator changes require explicit field-specific rationale in `adjudication` (e.g. key `rhythm_segments`). Retain both original review hashes and labels. Withhold disputed fields if evidence cannot settle them.

```bash
.venv/bin/python -m shrota.benchmark_p0 export benchmarks/p0-local.json \
  --audio-dir "$HOME/Downloads" --reviews benchmarks/p0-reviews \
  --selection benchmarks/p0-selection.json --output benchmarks/p0-gold.json
.venv/bin/python -m shrota.benchmark_p0 evaluate benchmarks/p0-gold.json --split blind_test
.venv/bin/python -m shrota.benchmark_p0 evaluate benchmarks/p0-gold.json --split diagnostic
```

Exact-rendition audit, two independent reviewer records and adjudication are required. A single conventional annotator export cannot bypass that rule. Evaluator measures routing, octave-invariant Sa, key (enharmonic equivalents), open-raga coverage, selective accuracy and explicit non-raga false accepts. Pulse and cycle candidates are exploratory, not confirmed. Complete annotated sam intervals support one-to-one phase-hypothesis and confirmed event metrics (250 ms tolerance for cycle markers, 70 ms for beats). Missing predictions count as misses; undefined precision is null. Current V18.1 has no confirmed rhythm-event output, so those measures describe abstention, not a verified detector.

## Percussion-aware feature corpus

Use existing Shrota reports generated with Demucs separation and generic stroke features. The 36-dimensional feature rows are acoustic percussion transients, **not** verified tabla bols. Each sample includes feature timestamp, generic acoustic feature vector, segment index, event targets (sam, downbeat, beat/matra), and source provenance. Labels are positive/negative/unknown (1/0/-1). Negative labels require exhaustive annotation over the corresponding interval. Unmatched references are explicitly counted. Original recordings are neither copied nor embedded.

```bash
.venv/bin/python -m shrota.percussion_corpus benchmarks/p0-local.json \
  --audio-dir "$HOME/Downloads" --reviews benchmarks/p0-reviews \
  --output artifacts/p0-percussion-next --include-diagnostics
```

For real training, use a gold manifest with `split: train` or `validation`/ `blind_test`, `training_rights: authorized` and a documented `rights_basis`. Do not mark authorized solely because the audio is accessible. Reviewed taal/matra count plus complete sam labels and both positive and negative transient examples are required. Training code must load only `training_eligible: true` rows; diagnostic rows have unknown event targets. The corpus checks a minimum of two train groups, one validation group and one blind-test group; actual research needs many more independent groups. The manifest and NPZ files are private and are not shareable by default.

Prioritize independently annotated cycle-marker datasets (e.g., CompMusic Hindustani Rhythm Dataset) and time-aligned percussion/bol resources (e.g., Tabla Solo Dataset) as future rights-cleared inputs. Obtain recording access separately, verify rendition and excerpt alignment, and import source annotations only with applicable permissions. The existing Saraga pitch-based rhythm corpus remains separate and is not a source of isolated percussion features. Neither external audio nor external labels were imported in this P0 pilot.

### Next acceptance criteria

- Recruit independent listeners and a separate curator; collect a frozen held-out set.
- Acquire authorized percussion-rich audio and exact aligned cycle references; verify split isolation.
- Expand beyond transient features to continuous band-onset evidence if aligned local drum stems become available.
- Fit a percussion-aware sam model only when the corpus contains independently reviewed training/validation/test labels; compare against the pitch-only V18.1 baseline using held-out recordings, report missed transients and false cycle detections.
