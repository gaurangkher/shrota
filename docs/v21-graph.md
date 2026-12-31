# V21 — musical evidence graph

The V21 research layer is an opt-in, deterministic graph projection of saved
Shrota analyses. It does not listen again, identify a performance, reconstruct
a melody, transcribe lyrics, or establish musical causation.

## Input and output

Run V20 (`shrota.musical_events.apply(report)`) first. If available, run V19.7
(`shrota.raga_intelligence.apply(report)`) before V21. Then:

```python
from shrota.musical_evidence_graph import apply
graph = apply(report)
```

The returned object is also attached as `report["musical_evidence_graph_v21"]`.
A standalone saved-report command is available:

```bash
.venv/bin/python -m shrota.musical_evidence_graph artifacts/analysis_with_v20.json \
  -o artifacts/analysis_with_v21.json
```

Use a new output path; this command never updates the input file. It preserves
all prior report fields. The graph includes version, status, recording hash,
nodes, edges, relation counts, coverage, availability flags, and limitations.
Missing V20 input produces an explicit `missing_v20_events` status rather
than synthesizing timed events. An empty V20 timeline produces
`no_timed_events`. Non-timed source-resolved V19.7 evidence can still be
represented. Duplicate event IDs, invalid time intervals, or inconsistent
recording hashes are rejected.

### Evidence nodes

- Event nodes use `event:<V20 event id>`, and carry interval, source certainty,
  and exact JSON pointers to both the V20 event and the original detector row.
  Features, pitch contours, pattern sequences, and lyrics are not copied.
- V19.7 raga candidate and evidence nodes are unconfirmed hypotheses. Source
  pointers must resolve into the original report before polarity edges are made.
- Independently fingerprinted contour-reference match nodes reference actual
  DTW hit records, not illustrative anchor curves. A different recording hash
  is necessary, but not proof of independent performances or artists.

Stable edge IDs hash endpoints, relation type, and source pointers. Every
edge has a relation-specific certainty field and, where applicable, numeric
timing metrics. IDs are report-local evidence identifiers, not persistent
musicological identifiers.

### Relations

| Relation | Meaning and limitation |
|---|---|
| `overlaps`, `co_occurs` | Positive intersection of two half-open intervals, or point containment/exact point coincidence; different event kinds only. Detectors can share an input, so this is not independent corroboration. |
| `precedes_temporally` | Nearest completed same-kind or other-kind event, with nonnegative time gap. No causal/semantic conclusion. |
| `supports_raga_hypothesis`, `contradicts_raga_hypothesis` | The existing V19.7 evidence polarity, referencing the original report row; not confirmed identification or elimination. |
| `referenced_by_raga_evidence` | Exact source-pointer match, or descendant source pointer and explicit intersecting evidence interval. Broad summary evidence without timestamps is not attached arbitrarily to individual events. |
| `shares_candidate_evidence_interval` | Exact same candidate and interval from a V20 catalogue hit and V19.7 catalogue/profile-motif evidence in different source tables; not proof of identical phrase content or independent confirmation. |
| `shared_catalogue_class` | Non-overlapping catalogue-pattern occurrences carrying the same V20 opaque class ID and detector identity. Not proof of a performed motif's exact recurrence. |
| `shared_independent_reference_match` | Non-overlapping actual match candidates to the same independently fingerprinted reference. A hash mismatch cannot rule out different encodings of one performance. |
| `represents_reference_match` | Existing V20 event points at exact contour-reference hit record, if present. |
| `adjacent_chord_candidate_change` | Different nonempty adjacent chord candidates from the same detector. Not a verified progression, cadence, or harmonic resolution. |
| `ornament_word_overlap`, `rhythm_word_overlap` | Reserved for explicitly reviewed, aligned, user-provided words; timing co-occurrence only, no proof of emphasis or poetic interpretation. |

The current V20 does not produce lyric events. The reserved future lyric
contract requires a `lyric_span` event with `features.provenance` object:
`source="user_provided"`, `timing_verified=true`, `reviewed=true`,
`recording_sha256` equal to the verified report recording hash. The event's
source locator must resolve to a row containing the same provenance and
interval. Otherwise the event is counted as unverified and excluded from all
temporal relations. The graph never includes lyric text.

### Density and interpretation

The temporal graph is sparse by design. Per arrival, the sweep keeps at
most 12 latest active candidates per other event kind, then emits at most
8 overlap partners, favoring distinct event kinds. Very dense event combinations are not exhaustively
represented. The coverage object counts bounded arrivals. Raga evidence
links to at most 8 individual events per evidence entry; coverage reports
omissions. Nearest-predecessor links are not all pairwise temporal orderings.

The graph provides a grounded basis for a later narration or query engine;
it does **not** claim that a word was intentionally emphasized, a raga
contradiction is definitive, or a harmonic chord change constitutes
resolution. Absence of data is explicitly recorded; absent evidence never
becomes a negative musical label.
