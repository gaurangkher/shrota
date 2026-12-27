# V19.1a — joint rhythmic structure

V19.1a is an opt-in interpretation layer on top of V19 continuous percussion features.
It does not perform new source separation or pitch tracking on report replay.
It works on isolated drums and explicitly identified HPSS/mix proxies; the latter
do not establish independent percussion evidence.

## Analysis profiles

Choose a profile explicitly. Both enable V19 continuous features, V19.1a and
V18.1 advanced interpretation, and request the pitch contour.

```bash
python -m shrota ~/Downloads/Araj.mp3 --separation demucs --tracker crepe \
  --profile research-full --cache-dir .shrota-cache \
  -o artifacts/analysis_araj_v191a.json
```

Replay a previous report without repeating audio processing:

```bash
python -m shrota artifacts/analysis_araj_v191.json --reassess \
  --profile research-full -o artifacts/analysis_araj_v191a_next.json
```

- `--profile acoustic`: acoustic inference, no automatically loaded learned models.
- `--profile research-full`: load the six existing local models and enable
  temporal raga hypotheses. Research-only Saraga-derived models retain their
  restrictions; they are not packaged or redistributed.
- `--models-dir /path/to/models`: directory for required models (default `models/`).
  Explicit model flags override their profile defaults.
- `--rhythm-v191a`: use the new layer without a named profile; the existing model
  flags remain individually opt-in.
- A missing profile model fails before extraction; the report records the SHA-256
  of each used model and actual extraction method. Model files changing mid-run fail.
- A saved V19 report must contain continuous onsets, not `--summary-only` output.
  Reassessment of an older report needs the original local audio and extraction
  or a user-attested aligned drum stem via the V19 workflow.

The profile loads `tonic-hmd-v16.json`, `raga-hmd-v16.json`,
`phrase-saraga-v17.json`, `phrase-pipeline-v173.json`,
`raga-open-v176.json`, and `rhythm-saraga-v18.json`. Overrides are logged.

## Components

1. **Pulse hierarchy.** Direct integer period ratios (2–8) group acoustic
   recurrences; short pulse hypotheses also allow 3:2, 4:3 and 5:4 ratios.
   Relative tolerance is 3.5%. Relationships are not transitive proofs of
   an underlying beat. The recurrence family list includes support counts
   and directly related periods, preserving all original ranked candidates.
2. **Adaptive pulse tracker.** Twelve-second windows at six-second hops
   independently estimate onset autocorrelation peaks at 40–300 BPM.
   A continuity-penalized dynamic program tracks a representative candidate,
   without interpolating across absent evidence. Alternative pulse levels and
   ambiguity are retained. A possible tempo-change interval requires stable
   representatives on both sides; a related competitive alternative makes the
   change a possible counting-level shift instead. No pulse is a confirmed matra.
3. **Rhythmic structure segmentation.** Long V19 windows are grouped by a fixed
   recurrence anchor and compatible competitive candidates. Each output lists
   matching periods and whether the top candidate itself matched. Unknown gaps
   and isolated candidate windows remain explicit. The reported first and last
   window edges are **support extents**, not exact musical boundaries. The
   possible transition interval is the overlap (or gap) between source windows.
4. **Parallel evidence.** Evaluate local pitch-event autocorrelation at
   measured acoustic periods; evaluate coarse harmonic-change correlations
   only with enough adjacent accepted one-second chord windows. Unknown chord
   observations do not become no-change labels. Bounded corroboration adds
   0.08 times positive correlation per available proxy to the existing
   heuristic percussion score. Keep original and joint rankings; no absent
   source is treated as contradictory evidence. The V18 pitch rhythm model,
   when provided, also runs in parallel even under harmonic routing. Its
   output remains a separate research hypothesis, not a third independent
   source or a verified rhythm label.
5. **Report integration.** The new top-level `rhythmic_structure` includes
   `tempo_track`, `tempo_changes`, `recurrence_families`,
   `recurrence_relations`, `sections`, `joint_windows` and
   `parallel_pitch_model`. Original V19 continuous evidence is unchanged.
   Main quality status distinguishes local recurrence hypotheses from
   legacy/global rhythm evidence. Reassessment invalidates stale V19.1a
   conclusions and profiles before optional recomputation.

## Validation and limitations

P0 evaluation adds isolated/proxy-separated top-1 joint period accuracy and
coverage against independently annotated steady sam-spacing intervals using
the same reference windows as V19.1. This is a period hypothesis metric, not
a sam detector metric. No diagnostic recording becomes held-out gold.
The heuristic thresholds are not calibrated. Overlapping windows, shared
acoustic sources, sparse harmonic observations and pitch proxy correlations
limit claims of independent corroboration. No named taal, meter, downbeat,
sam or laya is confirmed.

Three local diagnostic replays completed with exact original V19 features and
all six model fingerprints. Araj retained 5 s / 2.5 s related recurrence,
Tere Ishq Mein had a persistent approximately 1.7 s family with longer
multiples, and Madari's approximately 2.12 s and 6.38 s periods were related.
Most local pulse observations were ambiguous. Cross-source support was weak;
joint ranking did not change the top cycle in these three diagnostic reports.
These are not independent accuracy measurements.
