"""V21 auditable evidence graph from saved V20 events and V19.7 evidence.

Edges relate measurements and hypotheses; they never certify musicological
identity, reveal lyrics, transcribe melodies, or assert causal relationships.
"""
import argparse
from collections import defaultdict
import hashlib
import heapq
from itertools import islice
import json
import math
from pathlib import Path

VERSION = "21"
MAX_OVERLAP_PARTNERS = 8
MAX_ACTIVE_PER_KIND = 12
MAX_EVIDENCE_EVENT_LINKS = 8
RHYTHM_KINDS = {"pulse_window", "cycle_window", "rhythm_section", "sam_candidate",
                "phase_anchor", "cycle_hypothesis", "tempo_change", "percussion_attack"}
LIMITATIONS = [
    "Temporal edges describe timing of source events; co-occurrence does not imply emphasis, causation or verified musical identity.",
    "Raga evidence polarity reports the source detector's heuristic assessment, not confirmed raga identification.",
    "A shared catalogue class or independent reference match is a recurrence hypothesis, not a verified exact motif return.",
    "Tentative chord changes are not verified harmonic resolution; lyric interpretation requires separately reviewed words and timing.",
    "Overlap edges are bounded samples across different event kinds, not exhaustive relationships.",
]


def pointer(report, path):
    """Resolve an RFC 6901-style JSON pointer, returning None for absent input."""
    if not isinstance(path, str) or not path.startswith("/"):
        return None
    value = report
    try:
        for token in path.split("/")[1:]:
            token = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if not token.isdecimal():
                    return None
                value = value[int(token)]
            elif isinstance(value, dict):
                value = value[token]
            else:
                return None
    except (KeyError, IndexError, ValueError):
        return None
    return value


def stable_id(prefix, *fields):
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return prefix + ":" + hashlib.sha256(payload).hexdigest()[:24]


def finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def interval(a, b, duration=None):
    return finite(a) and finite(b) and 0 <= a <= b and (duration is None or b <= duration + 1e-6)


def valid_hash(value):
    return (isinstance(value, str) and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value.lower()))


def temporal_relation(a, b):
    """Half-open intervals; point events are exact timestamps."""
    s, e = a["start_s"], a["end_s"]
    u, v = b["start_s"], b["end_s"]
    if s == e and u == v:
        return ("co_occurs", {"time_s": s}) if s == u else None
    if s == e:
        return ("co_occurs", {"time_s": s}) if u <= s < v else None
    if u == v:
        return ("co_occurs", {"time_s": u}) if s <= u < e else None
    x, y = max(s, u), min(e, v)
    if x < y:
        return "overlaps", {"intersection_start_s": x, "intersection_end_s": y,
                            "overlap_s": y - x}
    return None


def is_reviewed_lyric(event, report):
    """Reserved explicit schema: user-provided and independently reviewed alignment."""
    p = event.get("features", {}).get("provenance", {})
    sha = report.get("source_sha256")
    loc = event.get("source_locator")
    source = pointer(report, loc)
    return (event["kind"] == "lyric_span" and isinstance(p, dict) and
            p.get("source") == "user_provided" and p.get("timing_verified") is True and
            p.get("reviewed") is True and valid_hash(sha) and
            p.get("recording_sha256") == sha and isinstance(source, dict) and
            source.get("provenance") == p and source.get("start_s") == event["start_s"] and
            source.get("end_s") == event["end_s"])


class Graph:
    def __init__(self, report):
        self.report = report
        self.nodes = {}
        self.edges = {}
        self.events = []
        self.event_by_locator = defaultdict(list)
        self.duration = report.get("duration_s")
        if not finite(self.duration) or self.duration < 0:
            self.duration = None
        self.coverage = {"v20_event_count": 0, "unresolved_event_sources": 0,
                         "bounded_overlap_events": 0, "raga_source_links_skipped": 0,
                         "raga_evidence_event_links_limited": 0,
                         "unverified_lyric_events": 0, "verified_lyric_events": 0,
                         "invalid_reference_matches_skipped": 0}
        self.available = {"timed_evidence": False, "raga_evidence": False,
                          "catalogue_class_recurrence": False, "independent_reference_recurrence": False,
                          "reviewed_lyric_alignment": False, "tentative_chord_transitions": False,
                          "verified_harmonic_resolution": False,
                          "verified_lyric_emphasis_or_interpretation": False}

    def node(self, n):
        if n["id"] in self.nodes and self.nodes[n["id"]] != n:
            raise ValueError("Graph node ID collision")
        self.nodes[n["id"]] = n
        return n["id"]

    def edge(self, source, target, relation, certainty, locators, **metrics):
        if source == target:
            return
        if source not in self.nodes or target not in self.nodes:
            raise ValueError("Graph edge references missing node")
        # Every edge links back to evidence in the input report. Direction
        # is role-explicit, canonical for symmetric temporal associations.
        if relation in {"overlaps", "co_occurs", "ornament_word_overlap", "rhythm_word_overlap"}:
            source, target = sorted((source, target))
        locators = sorted(set(p for p in locators if isinstance(p, str)))
        key = stable_id("edge", source, target, relation, locators)
        self.edges[key] = dict(id=key, from_node=source, to_node=target,
                               relation=relation, certainty=certainty,
                               source_locators=locators, metrics=metrics)

    def load_events(self):
        engine = self.report.get("musical_events_v20")
        if engine is None:
            return False
        if not isinstance(engine, dict) or str(engine.get("version")) != "20":
            raise ValueError("Expected V20 event engine version 20")
        events = engine.get("events")
        if not isinstance(events, list):
            raise ValueError("V20 events must be a list")
        digest = engine.get("recording_sha256", engine.get("source_recording_sha256"))
        if valid_hash(digest) and valid_hash(self.report.get("source_sha256")):
            if digest.lower() != self.report["source_sha256"].lower():
                raise ValueError("V20 event engine recording fingerprint mismatch")
        seen = set()
        for i, e in enumerate(events):
            if not isinstance(e, dict):
                raise ValueError("V20 event must be an object")
            event_id = e.get("id")
            kind = e.get("kind")
            if not isinstance(event_id, str) or not event_id or event_id in seen:
                raise ValueError("Missing or duplicate V20 event ID")
            if not isinstance(kind, str) or not kind:
                raise ValueError("Missing V20 event kind")
            if not interval(e.get("start_s"), e.get("end_s"), self.duration):
                raise ValueError("Invalid V20 event interval")
            if not isinstance(e.get("features", {}), dict):
                raise ValueError("V20 event features must be an object")
            seen.add(event_id)
            ep = "/musical_events_v20/events/" + str(i)
            origin = e.get("source_locator")
            resolved = pointer(self.report, origin) is not None
            if not resolved:
                self.coverage["unresolved_event_sources"] += 1
            reviewed_lyric = is_reviewed_lyric(e, self.report)
            if kind == "lyric_span":
                self.coverage["verified_lyric_events" if reviewed_lyric else "unverified_lyric_events"] += 1
            node_id = self.node(dict(id="event:" + event_id, node_type="event", event_id=event_id,
                                     kind=kind, start_s=e["start_s"], end_s=e["end_s"],
                                     source_locator=ep, original_source_locator=origin,
                                     original_source_resolved=resolved,
                                     source_certainty=e.get("certainty", "unspecified"),
                                     verified_lyric_alignment=reviewed_lyric if kind == "lyric_span" else None))
            ev = dict(e, node_id=node_id, event_pointer=ep, resolved=resolved,
                      reviewed_lyric=reviewed_lyric)
            self.events.append(ev)
            if resolved:
                self.event_by_locator[origin].append(ev)
        self.coverage["v20_event_count"] = len(self.events)
        self.available["timed_evidence"] = bool(self.events)
        self.available["reviewed_lyric_alignment"] = bool(self.coverage["verified_lyric_events"])
        return True

    def locators_for(self, *events):
        return [e["event_pointer"] for e in events]

    def temporal(self):
        # Different layers only for overlap; same-kind nearest predecessor
        # is linked separately. Active buckets preserve insertion order.
        active = defaultdict(dict)
        expiry = []
        completed = {}
        ordered = sorted((e for e in self.events if e["kind"] != "lyric_span" or e["reviewed_lyric"]),
                         key=lambda e: (e["start_s"], e["end_s"], e["id"]))
        # Separate end cursor for precedence; an active interval never
        # precedes another before its end.
        ended = sorted(ordered, key=lambda e: (e["end_s"], e["start_s"], e["id"]))
        cursor = 0
        for e in ordered:
            t = e["start_s"]
            while expiry and expiry[0][0] < t:
                _, kind, key = heapq.heappop(expiry)
                active[kind].pop(key, None)
            while (cursor < len(ended) and ended[cursor]["end_s"] <= t
                   and ended[cursor]["start_s"] < t):
                v = ended[cursor]
                completed[v["kind"]] = v
                cursor += 1
            possible = []
            clipped = False
            for kind, group in active.items():
                if kind == e["kind"]:
                    continue
                if len(group) > MAX_ACTIVE_PER_KIND:
                    clipped = True
                # Limit active candidates per kind using the most recent
                # starts; avoid quadratic graph generation on dense streams.
                for old_key in islice(reversed(group), MAX_ACTIVE_PER_KIND):
                    old = group[old_key]
                    relation = temporal_relation(old, e)
                    if relation:
                        possible.append((old, relation))
            possible.sort(key=lambda pair: (-pair[1][1].get("overlap_s", 0.0),
                                             -pair[0]["start_s"], pair[0]["id"]))
            # Favor diversity of cross-layer event kinds before spending
            # remaining budget on a second partner of one kind.
            first_by_kind = {}
            additional = []
            for pair in possible:
                kind = pair[0]["kind"]
                if kind in first_by_kind:
                    additional.append(pair)
                else:
                    first_by_kind[kind] = pair
            possible = list(first_by_kind.values()) + additional
            if clipped or len(possible) > MAX_OVERLAP_PARTNERS:
                self.coverage["bounded_overlap_events"] += 1
            for old, (r, metrics) in possible[:MAX_OVERLAP_PARTNERS]:
                self.edge(old["node_id"], e["node_id"], r, "observed_timing_relation",
                          self.locators_for(old, e), **metrics)
                kinds = {old["kind"], e["kind"]}
                if "lyric_span" in kinds:
                    other = e if old["kind"] == "lyric_span" else old
                    special = ("ornament_word_overlap" if other["kind"] in {"ornament_hypothesis", "pitch_gesture"}
                               else "rhythm_word_overlap" if other["kind"] in RHYTHM_KINDS else None)
                    if special:
                        self.edge(old["node_id"], e["node_id"], special,
                                  "timing_relation_not_semantic_emphasis",
                                  self.locators_for(old, e), **metrics)
            # Only nearest prior same-kind and closest prior other-kind,
            # making precedence an adjacency, not a fabricating causal edge.
            before = []
            same = completed.get(e["kind"])
            if same is not None:
                before.append(same)
            other = [v for k, v in completed.items() if k != e["kind"]]
            if other:
                before.append(max(other, key=lambda v: (v["end_s"], v["start_s"], v["id"])))
            for v in before:
                # Coincident point events are not temporal precedence.
                if v["id"] == e["id"] or v["end_s"] > t or not (v["start_s"] < t):
                    continue
                self.edge(v["node_id"], e["node_id"], "precedes_temporally",
                          "observed_timing_relation", self.locators_for(v, e),
                          gap_s=t-v["end_s"], adjacency_scope="nearest_completed_event_of_same_or_other_kind")
            active[e["kind"]][e["id"]] = e
            heapq.heappush(expiry, (e["end_s"], e["kind"], e["id"]))

    def catalogue_recurrence(self):
        groups = defaultdict(list)
        for e in self.events:
            f = e.get("features", {})
            key = f.get("motif_class_id")
            if (e["kind"] == "melodic_phrase_hypothesis" and e["resolved"] and
                    isinstance(key, str) and key and f.get("method") == "catalogue_pattern_match"):
                groups[(e.get("source"), e.get("detector_version"), key)].append(e)
        for group in groups.values():
            previous = None
            for e in sorted(group, key=lambda r: (r["start_s"], r["end_s"], r["id"])):
                if previous and previous["end_s"] <= e["start_s"] and previous["start_s"] < e["start_s"]:
                    self.edge(previous["node_id"], e["node_id"], "shared_catalogue_class",
                              "candidate_recurrence_not_exact_motif",
                              self.locators_for(previous, e), gap_s=e["start_s"]-previous["end_s"])
                    self.available["catalogue_class_recurrence"] = True
                # Prefer completed non-overlapping hits; overlapping
                # occurrences can be two descriptions of the same event.
                if previous is None or e["start_s"] >= previous["end_s"]:
                    previous = e

    def reference_recurrence(self):
        groups = defaultdict(list)
        m = self.report.get("melody", {})
        dtw = m.get("contour_dtw", {}) if isinstance(m, dict) else {}
        matches = dtw.get("matches", []) if isinstance(dtw, dict) else []
        if not isinstance(matches, list):
            return
        for i, item in enumerate(matches):
            if not isinstance(item, dict):
                continue
            ident = item.get("reference_id")
            fingerprint = item.get("recording_sha256")
            hits = item.get("matches", [])
            if not isinstance(hits, list):
                continue
            # An illustrative anchor curve or same-recording match cannot
            # establish an independent reference recurrence.
            if not isinstance(ident, str) or not ident or not valid_hash(fingerprint) or not valid_hash(self.report.get("source_sha256")) or fingerprint.lower() == self.report["source_sha256"].lower():
                self.coverage["invalid_reference_matches_skipped"] += len(hits)
                continue
            for j, hit in enumerate(hits):
                if not isinstance(hit, dict) or not interval(hit.get("start_s"), hit.get("end_s"), self.duration) or hit["start_s"] == hit["end_s"] or not finite(hit.get("mean_cost_cents")) or hit["mean_cost_cents"] < 0 or hit.get("reference_id") != ident:
                    self.coverage["invalid_reference_matches_skipped"] += 1
                    continue
                loc = f"/melody/contour_dtw/matches/{i}/matches/{j}"
                evidence_id = self.node(dict(id=stable_id("reference_evidence", loc),
                                             node_type="reference_match_evidence",
                                             start_s=hit["start_s"], end_s=hit["end_s"],
                                             source_locator=loc, reference_id=ident,
                                             reference_recording_sha256=fingerprint,
                                             source_certainty="uncalibrated_reference_match"))
                groups[(ident, fingerprint.lower())].append((hit, loc, evidence_id))
                for event in self.event_by_locator.get(loc, []):
                    self.edge(event["node_id"], evidence_id, "represents_reference_match",
                              "source_pointer_identity", [event["event_pointer"], loc])
        for group in groups.values():
            previous = None
            for hit, loc, key in sorted(group, key=lambda q: (q[0]["start_s"], q[0]["end_s"], q[1])):
                if previous is not None:
                    old, old_loc, old_key = previous
                    if old["end_s"] <= hit["start_s"] and old["start_s"] < hit["start_s"]:
                        self.edge(old_key, key, "shared_independent_reference_match",
                                  "candidate_recurrence_not_exact_motif", [old_loc, loc],
                                  gap_s=hit["start_s"]-old["end_s"])
                        self.available["independent_reference_recurrence"] = True
                if previous is None or previous[0]["end_s"] <= hit["start_s"]:
                    previous = (hit, loc, key)

    def raga(self):
        block = self.report.get("raga_intelligence_v197", {})
        candidates = block.get("candidates", []) if isinstance(block, dict) else []
        if not isinstance(candidates, list):
            return
        for i, item in enumerate(candidates):
            if not isinstance(item, dict) or not isinstance(item.get("raga"), str) or not item["raga"]:
                continue
            origin = f"/raga_intelligence_v197/candidates/{i}"
            key = self.node(dict(id=stable_id("raga_hypothesis", item["raga"], origin),
                                 node_type="raga_hypothesis", label=item["raga"],
                                 source_locator=origin, source_certainty="unconfirmed_hypothesis",
                                 status=item.get("status", "unspecified")))
            for category, relation in (("supported_by", "supports_raga_hypothesis"),
                                       ("contradicted_by", "contradicts_raga_hypothesis")):
                entries = item.get(category, [])
                if not isinstance(entries, list):
                    continue
                for j, evidence in enumerate(entries):
                    source = evidence.get("source") if isinstance(evidence, dict) else None
                    if pointer(self.report, source) is None:
                        self.coverage["raga_source_links_skipped"] += 1
                        continue
                    ep = f"{origin}/{category}/{j}"
                    intervals = [v for v in (evidence.get("intervals") or [])
                                 if isinstance(v, dict) and interval(v.get("start_s"), v.get("end_s"), self.duration)]
                    # Refer to evidence fields rather than duplicate arbitrary
                    # phrases, text, or note sequences into the graph.
                    ek = self.node(dict(id=stable_id("raga_evidence", ep, source),
                                        node_type="raga_evidence", evidence_kind=evidence.get("kind", "unspecified"),
                                        source_locator=ep, original_source_locator=source,
                                        source_certainty="source_reported_heuristic_evidence",
                                        intervals=[dict(start_s=v["start_s"], end_s=v["end_s"]) for v in intervals]))
                    self.edge(ek, key, relation, "source_reported_heuristic_evidence", [source, ep, origin])
                    self.available["raga_evidence"] = True
                    linked = []
                    for loc, events in self.event_by_locator.items():
                        if loc == source or (intervals and loc.startswith(source + "/")):
                            linked.extend(v for v in events if v["kind"] != "lyric_span" or v["reviewed_lyric"])
                    if intervals:
                        linked = [v for v in linked if any(temporal_relation(v, t) for t in intervals)]
                    linked.sort(key=lambda v: (v["start_s"], v["id"]))
                    if len(linked) > MAX_EVIDENCE_EVENT_LINKS:
                        self.coverage["raga_evidence_event_links_limited"] += len(linked) - MAX_EVIDENCE_EVENT_LINKS
                    for ev in linked[:MAX_EVIDENCE_EVENT_LINKS]:
                        self.edge(ev["node_id"], ek, "referenced_by_raga_evidence",
                                  "source_pointer_identity", [ep, source, ev["event_pointer"], ev["source_locator"]])
                    # The raga rule and V20 catalogue projector can point
                    # at different source tables for the same candidate and
                    # exact interval. Do not assert identity of detectors or
                    # phrase content; correlate these precise hypotheses only.
                    if (intervals and evidence.get("kind") in
                            {"catalogue_phrase_matches", "teaching_profile_motif_matches"}):
                        linked_ids = {ev["id"] for ev in linked}
                        similar = [ev for ev in self.events
                                   if ev["id"] not in linked_ids and ev["resolved"] and
                                   ev["kind"] == "melodic_phrase_hypothesis" and
                                   ev.get("features", {}).get("method") == "catalogue_pattern_match" and
                                   ev["features"].get("raga") == item["raga"] and
                                   any(abs(ev["start_s"]-t["start_s"]) <= 1e-6 and
                                       abs(ev["end_s"]-t["end_s"]) <= 1e-6 for t in intervals)]
                        similar.sort(key=lambda ev: (ev["start_s"], ev["id"]))
                        limit = max(0, MAX_EVIDENCE_EVENT_LINKS-len(linked))
                        self.coverage["raga_evidence_event_links_limited"] += max(0, len(similar)-limit)
                        for ev in similar[:limit]:
                            self.edge(ev["node_id"], ek, "shares_candidate_evidence_interval",
                                      "candidate_and_interval_match_not_independent_confirmation",
                                      [ep, source, ev["event_pointer"], ev["source_locator"]])

    def chord_transitions(self):
        chords = sorted((v for v in self.events if v["kind"] == "chord_window" and v["resolved"]),
                        key=lambda v: (v["start_s"], v["end_s"], v["id"]))
        for a, b in zip(chords, chords[1:]):
            # Only immediately adjacent acoustic chord windows with named,
            # different candidates from the same source and detector.
            x, y = a.get("features", {}).get("chord_candidate"), b.get("features", {}).get("chord_candidate")
            if (isinstance(x, str) and x.strip() and isinstance(y, str) and y.strip() and x != y and
                    a["source"] == b["source"] and a["detector_version"] == b["detector_version"] and
                    a["start_s"] < b["start_s"] and abs(a["end_s"]-b["start_s"]) <= 1e-6):
                self.edge(a["node_id"], b["node_id"], "adjacent_chord_candidate_change",
                          "uncalibrated_harmonic_hypothesis", self.locators_for(a, b),
                          boundary_s=b["start_s"])
                self.available["tentative_chord_transitions"] = True

    def build(self):
        has_v20 = self.load_events()
        if has_v20:
            self.temporal()
            self.catalogue_recurrence()
            self.chord_transitions()
        # Explicit source evidence can still be referenced if no timed
        # V20 observations exist. No temporal events are fabricated.
        self.reference_recurrence()
        self.raga()
        if not has_v20:
            status = "missing_v20_events"
        elif not self.events:
            status = "no_timed_events"
        else:
            status = "evidence_graph_available"
        counts = defaultdict(int)
        for edge in self.edges.values():
            counts[edge["relation"]] += 1
        missing = {
            "timed_evidence": "No V20 timed source events.",
            "raga_evidence": "No source-resolved V19.7 support or contradiction.",
            "catalogue_class_recurrence": "No non-overlapping V20 hits sharing a catalogue class.",
            "independent_reference_recurrence": "No non-overlapping, fingerprinted independent reference matches.",
            "reviewed_lyric_alignment": "No explicitly reviewed, user-supplied, recording-matched lyric timing.",
            "tentative_chord_transitions": "No adjacent changing chord candidates in resolved source data.",
            "verified_harmonic_resolution": "No independently verified functional harmonic resolution input.",
            "verified_lyric_emphasis_or_interpretation": "Timing alone cannot establish lexical emphasis or a poetic interpretation.",
        }
        return dict(version=VERSION, status=status,
                    source_recording_sha256=self.report.get("source_sha256"),
                    nodes=list(self.nodes.values()), edges=list(self.edges.values()),
                    relationship_counts=dict(sorted(counts.items())), coverage=self.coverage,
                    capabilities=self.available,
                    unavailable=[dict(capability=k, reason=missing[k]) for k, v in self.available.items() if not v],
                    limitations=list(LIMITATIONS))


def apply(report):
    if not isinstance(report, dict):
        raise ValueError("V21 requires a report object")
    report["musical_evidence_graph_v21"] = Graph(report).build()
    return report["musical_evidence_graph_v21"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("-o", "--output", required=True, type=Path)
    a = p.parse_args()
    try:
        report = json.loads(a.report.read_text())
        apply(report)
        with a.output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
    except (ValueError, KeyError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
