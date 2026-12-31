# V22–V24: evidence-grounded computational musicology

These optional layers extend V19.7–V21 without retraining detectors or changing default audio results. They are research prototypes, not a validated SLM or a substitute for listening.

## V22 — lyric alignment foundation

Input is a private user-provided JSON sidecar for the **exact recording**. Use `source_sha256` and `duration_s` from the existing analysis. Distinguish a supplied time interval, a human-attested reviewed interval, and a proposal. Line boundaries are required; each line's tokens must be all timed or all untimed. IDs should be opaque, not lyric text. Example (fabricated times and IDs; replace the placeholder digest):

```json
{
  "version": 1,
  "source": "user_provided",
  "recording_sha256": "REPLACE_WITH_REPORT_SOURCE_SHA256",
  "lines": [
    {"id": "line1", "start_s": 1.0, "end_s": 4.0,
     "tokens": [{"id": "w1", "syllables": 2}, {"id": "w2", "syllables": 1}]},
    {"id": "line2", "start_s": 5.0, "end_s": 8.0,
     "tokens": [{"id": "w3", "start_s": 5.2, "end_s": 6.0, "reviewed": false}]}
  ]
}
```

The optional `text` field may be supplied locally, but is not copied into the output. For truly independently listened-to timings only, set `reviewed: true` on the relevant timed tokens and add the top-level `review` object (`reviewer`, `method`, `independent_listening: true`). This is user attestation, not independent verification by the software. Store sidecars in ignored `datasets/lyrics/`, and do not publish private lyric material.

For untimed tokens, V22 merges intersecting vocal-proxy intervals within each line and generates monotonic word-time proposals weighted by user-provided syllable counts. It abstains if proxy coverage or duration is inadequate. A proposed span crossing pauses may include silence between vocal-proxy intervals. This is **not** syllable recognition, language identification, ASR or phonetic forced alignment; it cannot recover line times or missing text. Only reviewed exact-recording timings can participate in lyric overlap evidence in V21. Overlap is not proof of emphasis or poetic intention.

## V23 — local musicological knowledge retrieval

The local lexical index ranks project methodology guides, existing grammar-profile references, and existing catalogue-source cards using BM25-style scores. All inherited reference sources are marked not reverified. Rankings indicate relevance, not authority or musical confidence. No external materials are fetched. Optional custom concise, original summaries can be stored in an ignored `datasets/knowledge/cards.json` manifest:

```json
{"version": 1, "cards": [{
  "id": "local-example", "title": "Reference title", "topics": "taal cycle",
  "summary": "Your own concise summary of a permitted source.",
  "tradition": "hindustani", "user_authorized": true,
  "source": {"title": "Source title", "locator": "Page or stable URL",
    "author": "Source author", "rights_basis": "Your documented permission or rights basis"}
}]}
```

User cards are attributed, not automatically verified. Context retrieval runs across melodic, rhythm, vocal, harmonic, lyric and instrumental evidence plus candidate ragas. For ad hoc search:

```bash
.venv/bin/python -m shrota.music_knowledge 'Yaman raga chalan' --limit 5
```

## V24 — evidence-grounded reasoning

A deterministic claim builder consumes V19.7 raga hypotheses, phase status, V20 events, V21 relations, V22 review status, and V23 contextual citations. Claims carry stable IDs, explicit certainty labels and same-report JSON-pointer evidence locators. Unresolved evidence cannot support a claim. Contradictions and unavailable conclusions remain explicit. The builder describes detector outputs, reviewed timing and temporal association; it does not infer causation, song history, poetry meaning, intent, named performers or confirmed raga/taal. Knowledge cards provide context and cannot confirm recording-specific claims.

## Run on existing measurements

```bash
.venv/bin/python -m shrota.musicology artifacts/analysis_araj_v195.json \
  --storytelling -o artifacts/analysis_araj_v24.json
```

Use a fresh output filename if it already exists. Add `--lyrics datasets/lyrics/araj.json` and/or `--knowledge datasets/knowledge/cards.json` when you have appropriate local inputs. On a fresh audio run, use the existing CLI plus `--storytelling`, `--lyric-sidecar` and `--knowledge-cards` as appropriate. No lyric sidecar means an explicit lyric abstention, not an error. Original analysis fields are retained.

## Next research gates

- V22.1: phonetic/acoustic forced-alignment backend for user-supplied Hindi/Urdu and multilingual lyrics, with singing-domain segmentation, transliteration alignment, repeated refrain handling, and an independently annotated timing benchmark (word-boundary error, coverage, review burden and abstention).
- V23.1: permission-aware ingestion of documented musicology sources, passage provenance/versioning, multilingual concept linking, and expert relevance/faithfulness evaluation. Establish verified scholarly reference cards before historical claims.
- V24.1: structured evidence queries and claim-level validation with contradiction tests, expert assessment, and grounded narrative generation. Separate lexical/literary interpretations from timing and acoustic facts. Do not train or promote a model without independent evaluation.
