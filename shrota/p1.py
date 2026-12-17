"""P1 extraction and interpretation; all identities remain hypotheses."""
from .ornaments import ornaments
from .contour_dtw import built_in_alignments
from .acoustic import vocal_windows,stroke_windows,vocalist_report
from .tabla import tabla_report

def enrich_contour(m,hz):
    m["ornaments"]=ornaments(hz,m.get("sa_hz"))
    m["contour_dtw"]=dict(status="reference_bank_required",
                         illustrative_alignments=built_in_alignments(hz,m),matches=[],
                         confirmed=False)

def unavailable(reason):
    return dict(status="unavailable",reason=reason,confirmed=False)

def audio_evidence(report,lead,drums,hz):
    if lead is not None:
        report["vocalists"]=vocalist_report(vocal_windows(lead,hz))
    elif "windows" in (report.get("vocalists") or {}):
        report["vocalists"]=vocalist_report(report["vocalists"]["windows"])
    else:
        report["vocalists"]=unavailable("An isolated vocal stem is required.")
    if drums is not None:
        report["tabla"]=tabla_report(stroke_windows(drums),(report.get("percussion") or {}).get("profiles",[]))
    elif "strokes" in (report.get("tabla") or {}):
        report["tabla"]=tabla_report(report["tabla"]["strokes"],(report.get("percussion") or {}).get("profiles",[]))
    else:
        report["tabla"]=unavailable("An isolated drum stem is required.")
