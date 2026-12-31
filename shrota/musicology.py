"""Opt-in V19.7/V20/V21 evidence synthesis on an existing Shrota JSON report."""
import argparse
import json
from pathlib import Path

from . import raga_intelligence, musical_events, musical_evidence_graph


def apply(report,*,storytelling=False,lyrics=None,knowledge=None):
    """Add all three layers in dependency order; do not rerun audio detectors."""
    extended=storytelling or lyrics is not None or knowledge is not None
    if extended:
        from . import lyric_alignment
        lyric_alignment.apply(report,lyrics)
    raga_intelligence.apply(report)
    musical_events.apply(report)
    musical_evidence_graph.apply(report)
    if extended:
        from . import music_knowledge, music_reasoning
        music_knowledge.apply(report,knowledge)
        music_reasoning.apply(report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path);p.add_argument("-o","--output",required=True,type=Path)
    p.add_argument("--storytelling",action="store_true",help="Add V22-V24 lyric/knowledge/reasoning layers")
    p.add_argument("--lyrics",type=Path,help="Exact-recording user-provided lyric sidecar")
    p.add_argument("--knowledge",type=Path,help="Authorized local concise reference cards")
    a=p.parse_args()
    try:
        if a.output.exists():raise ValueError("Output already exists")
        report=json.loads(a.report.read_text())
        apply(report,storytelling=a.storytelling,lyrics=a.lyrics,knowledge=a.knowledge)
        with a.output.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
        print(json.dumps({"output":str(a.output),"raga_relationship":report["raga_intelligence_v197"]["relationship"],
                          "events":len(report["musical_events_v20"]["events"]),
                          "graph_nodes":len(report["musical_evidence_graph_v21"]["nodes"]),
                          "graph_edges":len(report["musical_evidence_graph_v21"]["edges"])},indent=2))
    except (ValueError,OSError,KeyError,TypeError) as e:p.error(str(e))


if __name__=="__main__":main()
