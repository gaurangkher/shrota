# V20 — unified musical event engine

V20 creates a deterministic, inspectable timeline **from the existing analysis report**.
It does not run a detector, decode audio, or infer a new musical identity. A timestamp
that is not present in original evidence is not invented. Overlapping windows and
alternative labels stay separate; absence of an event does not prove absence of
musical activity.

## Schema

`shrota.musical_events.apply(report)` attaches `musical_events_v20` and returns that
object, preserving all other report fields. `build(report)` is non-mutating.

- `version`: "20"
- `recording_sha256`: exact report recording fingerprint if present and syntactically
  valid; otherwise null (report-local IDs, not cross-recording identity)
- `recording_duration_s`, `event_id_scope`
- `events`: sorted by start/end/kind/source locator, stable deterministic IDs
- `counts_by_kind`, `coverage`, `invalid_timed_rows`, `research_only`, `limitations`

Each event has the following fields:

| Field | Purpose |
| --- | --- |
| `id` | Hash-scoped stable ID using version, recording fingerprint, source locator, kind and exact start/end |
| `kind` | Typed event family |
| `start_s`, `end_s` | Source timestamps, in recording seconds; equal values indicate point evidence |
| `source`, `source_locator` | Logical producer and JSON Pointer to the original report |
| `detector_version`, `source_provenance` | Source-reported version and available model hash, license, method or acoustic source (unversioned sources are explicitly marked) |
| `features`, `alternatives` | Whitelisted descriptive features and alternate source hypotheses |
| `confidence`, `confidence_kind` | Null unless a separately calibrated confidence representation exists; currently null |
| `certainty`, `confirmed` | Estimated measurement, analysis partition or hypothesis only. Confirmed is false |
| `research_only` | Present when the source identifies itself as research-only |

Numeric detector scores and alternatives are **not probabilities or independent votes**.
Invalid/nonfinite/out-of-recording intervals are excluded and counted, not clipped into
invented times. Missing/unsupported sources produce no events, and `coverage` records
which domains have timestamped evidence.

## Evidence families

| Domain | Observations projected |
| --- | --- |
| Melodic | Stable pitch-region boundaries, catalogue motif-match and learned phrase proposal windows, temporal raga hypotheses and uncertain transition intervals |
| Tonal | Section-level Sa estimates, preserving inherited Sa provenance rather than asserting modulation |
| Expressive | Ornament-like and pitch gesture candidates with shape measurements |
| Harmonic | Chord template-window candidates and abstentions, with template fit/margin |
| Rhythmic | Local pulse/cycle candidates, pulse changes, isolated sam/phase-anchor candidates, inferred cycle and possible tempo/phase changes |
| Vocal | Timed anonymous acoustic segment proxies; no singer identification |
| Instrumental | Timed drum transients; no named instrument or bol identification |
| Structural | Existing analysis windows and heuristic rhythm sections; no inferred verses, choruses, or semantic form |
| Lyric | Not assessed: no independently verified lyric alignment in current reports |

A catalogue motif-match event carries an opaque `motif_class_id` so V21 can express
recurrence of the same catalogue hypothesis without outputting the encoded motif.
This indicates a matching class, not a verified distinctive motif or identical performance.
V20 neither copies pitch contours, individual pitches, decoded swara sequences, raw
acoustic vectors or lyrics nor creates a timestamped score. Source pointers allow local
audit against the already-authorized report. Research-only source flags and applicable
model provenance are retained; keep generated timelines local.

The engine reuses source data which may be subject to known dataset limitations and
uncalibrated decisions. Alignment among detectors, independent evidence, cross-domain
generalization, lyric/music alignment, instrument recognition, semantic structure, and
expressive intent require additional validated inputs. Do not interpret this projection
as their implementation.
