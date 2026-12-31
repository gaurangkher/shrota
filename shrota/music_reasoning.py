"""V24: rule-based, evidence-linked musicology reasoning and explicit abstention."""
import argparse
import hashlib
import json
from pathlib import Path

from .musical_evidence_graph import pointer

VERSION="24"
LIMITATION=("Evidence synthesis, not independent listening or a trained music SLM. "
            "Claims describe what detectors and reviewed inputs support; uncertainty and contradictions "
            "remain explicit. No generated or retrieved lyric text, causal intent, or verified identity.")


def build(report):
    raga=report.get("raga_intelligence_v197",{})
    events=report.get("musical_events_v20",{})
    graph=report.get("musical_evidence_graph_v21",{})
    retrieval=report.get("music_knowledge_v23",{})
    lyrics=report.get("lyric_alignment_v22",{})
    knowledge={}
    for i,r in enumerate(retrieval.get("retrievals",[])):
        for j,c in enumerate(r.get("results",[])):
            knowledge.setdefault(c["id"],{"id":c["id"],"source":c["source"],"source_status":c["source_status"],
                                         "locator":f"/music_knowledge_v23/retrievals/{i}/results/{j}"})
    claims=[]
    def emit(section,text,certainty,locators,guide=None):
        # No unsupported claims: every pointer must resolve in the same
        # saved report. A missing value is not a measurement.
        locators=list(dict.fromkeys(locators))
        if not locators or any(pointer(report,p) is None for p in locators):return
        citations=[knowledge[guide]] if guide in knowledge else []
        claim_key="claim_"+hashlib.sha256(json.dumps([section,text,locators],ensure_ascii=False).encode()).hexdigest()[:18]
        claims.append(dict(id=claim_key,section=section,statement=text,certainty=certainty,
                           evidence_locators=locators,knowledge_citations=citations,confirmed=False))
    if raga:
        rel=raga.get("relationship")
        selected=raga.get("selected_raga")
        if selected and rel in ("strict_raga_compatible_hypothesis","raga_inspired_hypothesis"):
            emit("Melodic DNA",f"The raga evidence layer returns {selected} as an unconfirmed candidate ({rel.replace('_',' ')}).",
                 "hypothesis",["/raga_intelligence_v197/relationship","/raga_intelligence_v197/selected_raga"],"guide-raga")
        elif rel:
            emit("Melodic DNA",f"Raga relationship: {rel.replace('_',' ')}. The available evidence does not establish an exact raga identity.",
                 "abstention",["/raga_intelligence_v197/relationship"],"guide-raga")
        for i,c in enumerate(raga.get("candidates",[])[:3]):
            if not c.get("contradicted_by"):continue
            emit("Melodic DNA",f"Candidate {c['raga']} has {len(c['supported_by'])} supporting and {len(c['contradicted_by'])} contradictory cues in the existing evidence synthesis; these are not independent votes.",
                 "contradictory_evidence",[f"/raga_intelligence_v197/candidates/{i}/raga",f"/raga_intelligence_v197/candidates/{i}/supported_by",f"/raga_intelligence_v197/candidates/{i}/contradicted_by"],"guide-raga")
    phase=report.get("rhythm_v195",{})
    if phase.get("status"):
        emit("Rhythm and cycle",f"The research phase tracker reports {phase['status'].replace('_',' ')} with {len(phase.get('phase_chains',[]))} candidate phase chains; no confirmed sam or taal follows from this alone.",
             "hypothesis" if phase.get("phase_chains") else "abstention",["/rhythm_v195/status","/rhythm_v195/phase_chains"] if "phase_chains" in phase else ["/rhythm_v195/status"],"guide-phase")
    elif report.get("rhythmic_structure",{}).get("status"):
        emit("Rhythm and cycle","Acoustic rhythmic structure is available as hypotheses, not a confirmed named taal or laya.",
             "hypothesis",["/rhythmic_structure/status"],"guide-taal")
    for domain,section,guide in (("vocal","Voice and expression","guide-instrument"),
                                 ("expressive","Voice and expression","guide-ornament"),
                                 ("instrumental","Instrumentation","guide-instrument"),
                                 ("harmonic","Harmony","guide-harmony")):
        d=events.get("coverage",{}).get(domain,{})
        n=d.get("event_count",0)
        if n:
            emit(section,f"The event timeline contains {n} {domain} evidence events. They are detector projections, not independently verified musical identities or artistic intentions.",
                 "reported_measurement",[f"/musical_events_v20/coverage/{domain}"],guide)
    if lyrics.get("status"):
        n=lyrics.get("reviewed_word_count",0);p=lyrics.get("proposed_word_count",0);u=lyrics.get("unverified_word_count",0)
        emit("Poetry and music",f"Lyric timing has {n} human-attested reviewed tokens and {p} unverified proposals and {u} supplied but unreviewed timings. Meaning and lexical emphasis are not inferred from timing alone.",
             "reported_review" if n else "abstention",["/lyric_alignment_v22/status","/lyric_alignment_v22/reviewed_word_count","/lyric_alignment_v22/proposed_word_count","/lyric_alignment_v22/unverified_word_count"],"guide-lyric")
    # The graph is the only source of temporal relations used below.
    # A graph overlap is explicitly not a causal musical explanation.
    relations={"ornament_word_overlap":("Poetry and music","A reviewed lyric token overlaps an ornament-like or pitch-gesture event.","guide-lyric"),
               "rhythm_word_overlap":("Poetry and music","A reviewed lyric token overlaps a rhythmic candidate event.","guide-lyric"),
               "adjacent_chord_candidate_change":("Harmony","Adjacent chord-window candidates differ; this does not verify functional resolution.","guide-harmony"),
               "shared_catalogue_class":("Musical connections","Two events share a catalogue reference class; this is not a verified exact motif return.","guide-raga")}
    seen=set()
    for i,e in enumerate(graph.get("edges",[])):
        kind=e.get("relation")
        if kind not in relations or kind in seen:continue
        loc=e.get("source_locators",[])
        if not loc or any(pointer(report,p) is None for p in loc):continue
        section,text,guide=relations[kind]
        emit(section,text,"temporal_association_not_causal",[f"/musical_evidence_graph_v21/edges/{i}",*loc],guide)
        seen.add(kind)
    sections=[]
    for section in dict.fromkeys(c["section"] for c in claims):
        sections.append(dict(title=section,claim_ids=[c["id"] for c in claims if c["section"]==section]))
    return dict(version=VERSION,status="evidence_grounded_hypotheses" if claims else "insufficient_evidence",
                claims=claims,sections=sections,unsupported_topics=["verified poetic interpretation","composer intention","named singer/instrument identity","verified harmonic resolution","confirmed raga/taal without independent evidence"],
                limitations=[LIMITATION,"Knowledge cards are contextual references, not evidence of a recording-specific claim."])


def apply(report):
    result=build(report);report["music_reasoning_v24"]=result;return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);p.add_argument("-o","--output",required=True,type=Path)
    a=p.parse_args()
    try:
        r=json.loads(a.report.read_text());apply(r)
        with a.output.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    except (ValueError,OSError,KeyError,TypeError) as e:p.error(str(e))


if __name__=="__main__":main()
