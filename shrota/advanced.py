"""Opt-in V17.4–V18.1 interpretation layer; supports immutable report replay."""
import argparse
import json
from pathlib import Path
from .framework import framework,harmony_aware_tonic,FRAMEWORKS
from . import open_raga,rhythm_learning,meter


def apply(report,*,framework_mode="auto",open_raga_model=None,rhythm_model=None):
    route=framework(report,framework_mode);tonal=harmony_aware_tonic(report,route)
    result=dict(version="18.1",framework=route,tonal_centers=tonal,
                open_raga=open_raga.apply(report,route,tonal,open_raga_model),
                learned_rhythm=rhythm_learning.apply(report,rhythm_model,route["route"]),
                western_meter=meter.apply(report,route["route"]))
    # Original historical laya fields can disagree because one refers to
    # measured pulse and the other to the conventional counting prior.
    rhythm=report.get("rhythm",{});interp=rhythm.get("pulse_interpretation",{})
    result["rhythmic_interpretation"]=dict(measured_pulse_bpm=rhythm.get("bpm"),
        preferred_counting_bpm=interp.get("preferred_bpm") if route["interpret_taal"] else None,laya_hypothesis=interp.get("laya_hypothesis") if route["interpret_taal"] else None,
        laya_confirmed=False,matra_unit_confirmed=False,
        limitation="Use preferred-counting hypothesis only; do not equate a pulse rate with verified laya. Harmonic-only route suppresses laya interpretation.")
    report["advanced_analysis"]=result
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report");p.add_argument("-o","--output",required=True)
    p.add_argument("--framework",choices=FRAMEWORKS,default="auto");p.add_argument("--open-raga-model")
    p.add_argument("--rhythm-model");p.add_argument("--allow-research-only",action="store_true");a=p.parse_args()
    if a.rhythm_model and not a.allow_research_only:p.error("Saraga rhythm use requires --allow-research-only")
    try:
        path=Path(a.output)
        if path.exists():raise ValueError("Output already exists")
        report=json.loads(Path(a.report).read_text())
        r=apply(report,framework_mode=a.framework,open_raga_model=a.open_raga_model,rhythm_model=a.rhythm_model)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
        print(json.dumps(dict(framework=r["framework"]["route"],tonal_centers=r["tonal_centers"]["status"],
                              raga=r["open_raga"]["status"],rhythm=r["learned_rhythm"]["status"],
                              meter=r["western_meter"]["status"]),indent=2))
    except (OSError,ValueError,KeyError) as exc:p.error(str(exc))


if __name__=="__main__":main()
