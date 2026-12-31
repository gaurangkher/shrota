# V19.7 — Generalized raga intelligence (exploratory synthesis)

V19.7 adds an opt-in interpretation layer for previously extracted evidence.
It does not train another classifier, extend the catalogue with unsourced
ragas, certify a performance, or replace the upstream raga, tonic, harmony,
and phrase outputs. It works offline on a report from an authorized local
recording; no new audio retrieval or reconstruction is performed.

```bash
.venv/bin/python -m shrota.raga_intelligence \
  artifacts/analysis_araj_v195.json -o artifacts/analysis_araj_v197.json
```

The new `raga_intelligence_v197` field has these major parts:

- `relationship`, `selected_raga`, `status`: recording-level exploratory
  interpretation and optional exact candidate. A null candidate is an explicit
  abstention, not an assertion that the recording has no raga.
- `candidates`: all upstream catalogue candidates (including quality-limited
  candidates), preserving their source ranks. Each has `supported_by`,
  `contradicted_by`, `limitations`, `metrics`, and source JSON pointers.
  Evidence cues refer to actual upstream fields and may reference
  nonoverlapping measured time spans.
- `swara_hierarchy`: observed stable-note proportions, duration, incoming and
  outgoing direction counts, ornament-like counts, and rest proxies. They
  describe prominence, not a certified vadi/samvadi or nyas.
- `related_raga_comparisons`: explicit same-inventory/family ambiguities and
  preexisting positive/contrasting pairwise evidence. A shared scale does not
  discriminate between ragas.
- `unknown_raga_status`, `open_set_blockers`: explicitly distinguish an
  absent open-set model from an existing gate that abstained. The upstream
  HMD open-set calibration used class-masked pseudo-unknowns, so abstention
  does not prove a genuine unknown-raga recording.
- `temporal_influences` and `temporally_distinct_influence_pairs`: repeated
  local candidate hypotheses with disjoint timing; no asserted identity or
  verified transition.

## Classification policy

The relationship is one of:

| Value | Meaning |
|---|---|
| `undetermined` | Insufficient quality, competing tonal centers, or no supported inventory |
| `scale_compatible_only` | Stable pitches fit catalogue inventory(s) but exact-raga evidence or discrimination is insufficient; harmonic-route evidence is not promoted |
| `raga_inspired_hypothesis` | Single candidate has specifically supportive phrase, comparison, or reference evidence; strict-form verification is absent |
| `strict_raga_compatible_hypothesis` | Strong acoustic compatibility and existing independent model-type agreement for a classical route; never asserts strict performance |
| `mixed_influence_hypothesis` | Multiple repeatedly supported, temporally disjoint, non-related local hypotheses; never implies intentional mixing |

All values except `undetermined` are descriptions of evidence, not genre
or compositional intent. Strict-raga confirmed and unknown-raga confirmed
flags are always false. A named hypothesis does not mean a recognised
traditional form is present. If more than one credible recording-level
candidate appears, the result abstains instead of treating conflicting
hypotheses as a mixture. Explicit pairwise contradictions, open-set
disagreement, or remaining same-inventory/family alternatives block an exact
selection. A `mixed_influence_hypothesis` intentionally does not select one
raga name.

Rules are fixed engineering heuristics, not validation-calibrated scoring:
a minimum 20% stable-melody coverage and nonambiguous Sa; candidate duration
fit >= 0.85, expected degree support >= 0.70, and no upstream quality
blockers. A discriminating candidate needs at least one catalogue-distinctive
motif and two nonoverlapping measured examples (or recorded pairwise positive
cues, or multi-recording reference support). Shared or missing motifs are
not violations. A strict-*compatible* label additionally requires
an automatic classical route, <= 2.5% outside-inventory stable-note mass,
at least two distinct templates and three disjoint examples, positive
directional context, no conflicting cues, and an existing open-set
selective hypothesis agreeing with the candidate. Related alternatives
remain unconfirmed even in that case.

Directional context compares measured consecutive stable-note pairs against
the inventories in the existing sourced aroha/avaroha teaching profiles
(not exact transitions). Only >=100ms notes separated by <=160ms are
considered; no filling unvoiced gaps. Eight observations and 85% directional
inventory compatibility give contextual support; >=4 conflicting pairs and
<70% fit are a tension, not a musicological prohibition. Profile motif,
vadi/samvadi emphasis, nyas proxy and oscillation-like cues remain
descriptive, may be correlated, and do not certify grammar. No raw pitch
sequence is duplicated into the new interpretation.

For mixed-influence hypotheses, use explicitly preferred temporal windows
with positive distinctive phrase evidence. Require two nonoverlapping
windows per label and no overlap between the retained windows of different
labels; same inventory/family rivals remain unresolved. Older reports may
use unique positive section hypotheses when temporal windows are absent.
No unknown interval is filled with an inferred label.

## Evaluation and limitations

Run `.venv/bin/python -m unittest tests.test_v197 -v` for synthetic tests of
quality and open-set abstention, overlapping evidence deduplication,
candidate contradiction, multi-influence guards, strict-compatible
nonconfirmation, and report preservation.

The existing user-local Araj V19.5 report yields scale-compatible evidence
only, with no exact selected raga; its Yaman-family matches are shared.
Tere Ishq Mein's V19.1a report abstains due to competing tonal centers;
Madari's saved V19.1 report retains scale compatibility only because
the harmonic route does not establish raga identity. These are
diagnostic replays of previously inspected recordings, not independent
musicological validation.

Catalogue scope is Hindustani, and even there it is incomplete. Do not use
these rules to label Carnatic, Western, folk, or fusion material simply from
a matching inventory. Genuine unknown-raga performance, mixed-influence
accuracy, strict-versus-inspired distinctions, ornament-aware recognition,
and confidence calibration require rights-cleared, independently reviewed
material with artist/session isolation before a default profile is justified.
No claim of learned generalization or model performance improvement is made.
