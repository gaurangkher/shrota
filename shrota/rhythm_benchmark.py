"""V19.6: preregistered cross-domain rhythm evaluation and error analysis."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from . import benchmark_p0 as p0
from .annotator import number, read, sha
from .sam_model import accent_scores, peaks
from .percussion_v19 import FIRST, CLOCK, BANDS

VERSION="19.6"
METHODS=("acoustic_accent","v19_grid_proxy","v195_standalone","v195_phase")
TOLERANCES=(.07,.25)
LIMITATION=("Exact-rendition two-reviewer P0 gold required. Blind status relies on a manual "
            "artist/session/alternate-rendition audit in addition to exact hash checks. "
            "Scores are exploratory candidate events, not confirmed musical labels. "
            "Diagnostic and blind results are never pooled; no calibrated posterior is available.")


def digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def exposures(paths):
    hashes=set(); fingerprints=[]
    for path in paths:
        d=read(path)
        fingerprints.append(sha(path))
        if isinstance(d.get("recordings"),list):
            hashes.update(r["recording_sha256"] for r in d["recordings"] if digest(r.get("recording_sha256")))
        elif isinstance(d.get("songs"),list):
            hashes.update(r["recording_sha256"] for r in d["songs"] if digest(r.get("recording_sha256")))
        elif digest(d.get("source_sha256")):hashes.add(d["source_sha256"])
        else:raise ValueError("Unsupported exposure manifest: "+str(path))
        if not any(digest(r.get("recording_sha256")) for r in d.get("recordings",d.get("songs",[]))) and not digest(d.get("source_sha256")):
            raise ValueError("Exposure manifest has no recording hashes: "+str(path))
    return hashes,sorted(set(fingerprints))


def exact_report(root,e):
    if not digest(e.get("recording_sha256")) or not e.get("report"):
        raise ValueError("Missing exact recording fingerprint or report")
    path=(root/e["report"]).resolve()
    report=read(path)
    if report.get("source_sha256")!=e["recording_sha256"] or not number(report.get("duration_s")) or report["duration_s"]<=0:
        raise ValueError("Recording fingerprint/duration mismatch")
    return report,path


def audit(manifest,split,exposure_paths=()):
    path=Path(manifest);data=p0.inventory(read(path));known,hashes=exposures(exposure_paths)
    rows=[]
    for e in data["songs"]:
        if e["split"]!=split:continue
        blockers=[];features=[];gold=False
        if split=="blind_test" and e.get("recording_sha256") in known:blockers.append("known_exact_exposure")
        try:
            report,_=exact_report(path.parent,e)
            features=[k for k in ("percussion_v19","rhythmic_structure","rhythm_v195") if k in report]
            if e.get("status")=="reviewed":
                ann=p0.reviewed(e,report)
                gold=bool(ann.get("rhythm_segments"))
                if not gold:blockers.append("review_has_no_rhythm_segments")
            else:blockers.append("pending_independent_review")
        except (ValueError,OSError,KeyError,TypeError) as exc:blockers.append(str(exc))
        rows.append(dict(id=e["id"],domain=e["domain"],group=e["group"],features=features,
                         rhythm_gold=gold,blockers=blockers))
    return dict(version=VERSION,split=split,recordings=len(rows),groups=len({r["group"] for r in rows}),
                known_exposure_hashes=len(known),exposure_manifest_sha256=hashes,
                rhythm_gold_ready=sum(r["rhythm_gold"] and not r["blockers"] for r in rows),
                by_domain=dict(Counter(r["domain"] for r in rows)),recording_status=rows,
                missing_independent_gold=not any(r["rhythm_gold"] and not r["blockers"] for r in rows),
                limitation=LIMITATION)


def clean_times(values,duration):
    if not isinstance(values,list) or any(not number(v) or not 0<=v<=duration for v in values):
        raise ValueError("Invalid prediction timestamps")
    return sorted(set(float(v) for v in values))


def predictions(report):
    duration=report["duration_s"];v=report.get("percussion_v19",{});r=report.get("rhythm_v195",{})
    methods={k:dict(available=False,times_s=[],reason="missing_detector") for k in METHODS}
    if "onset_flux" in v:
        clock=v.get("onset_clock",{});x=np.asarray(v["onset_flux"],dtype=float)
        if not x.size:x=x.reshape(0,6)
        if (clock.get("first_s")!=FIRST or clock.get("hop_s")!=CLOCK or clock.get("bands_hz")!=[list(b) for b in BANDS]
                or x.shape!=(clock.get("frames"),6) or not np.isfinite(x).all() or np.any(x<0)):
            raise ValueError("Invalid frozen onset evidence")
        times=[FIRST+i*CLOCK for i in peaks(accent_scores(x),.5)] if len(x) else []
        methods["acoustic_accent"]=dict(available=True,times_s=clean_times(times,duration),reason="fixed_threshold_0.5")
    if "windows" in v:
        windows=v["windows"];times=[]
        for i,w in enumerate(windows):
            candidates=w.get("cycle_hypotheses",[])
            if not candidates:continue
            c=candidates[0];a,b=w["start_s"],w["end_s"];p=c["period_s"]
            profile=c.get("accent_profile") or {};accents=profile.get("relative_accent_profile",[])
            if not number(p) or p<=0 or not accents or not number(profile.get("grid_offset_s")):continue
            offset=(profile["grid_offset_s"]+int(np.argmax(accents))*p/len(accents))%p
            # Own the central region of overlapping windows, not duplicate grids.
            lo=(a+windows[i-1]["end_s"])/2 if i and windows[i-1]["end_s"]>a else a
            hi=(b+windows[i+1]["start_s"])/2 if i+1<len(windows) and windows[i+1]["start_s"]<b else b
            times.extend(float(t) for t in np.arange(a+offset,b,p) if lo<=t<hi and t<=duration)
        methods["v19_grid_proxy"]=dict(available=True,times_s=clean_times(times,duration),reason="strongest_folded_accent_not_sam")
    if r.get("version")=="19.5":
        if "standalone_sam_candidates_s" in r:
            methods["v195_standalone"]=dict(available=True,times_s=clean_times(r["standalone_sam_candidates_s"],duration),reason=r.get("status"))
        if "phase_chains" in r:
            available=r.get("status") in ("parallel_phase_hypotheses","abstained_no_supported_phase_chain")
            pts=[t for c in r["phase_chains"] for t in c["observed_anchors_s"]]
            methods["v195_phase"]=dict(available=available,times_s=clean_times(pts,duration),reason=r.get("status"))
    cycles=[]
    for c in r.get("cycle_hypotheses",[]):
        a,b=c.get("start_s"),c.get("end_s")
        if not number(a) or not number(b) or not 0<=a<b<=duration:raise ValueError("Invalid candidate cycle")
        cycles.append(dict(start_s=a,end_s=b,count_hypothesis=c.get("count_hypothesis"),native_rate=c.get("native_rate",{})))
    names=[c["label"] for c in r.get("named_taal_hypotheses",[]) if isinstance(c.get("label"),str)]
    return dict(methods=methods,cycle_hypotheses=cycles,recording_name_hypotheses=sorted(set(names)),
                source=v.get("source"),culture=r.get("culture"),model_fingerprints=r.get("model_fingerprints"),
                bundle_sha256=r.get("bundle_sha256"),validation_selected_method=r.get("validation_selected_method"))


def roster(e):
    return {k:e.get(k) for k in ("id","domain","group","split","recording_sha256","development_exposed")}


def freeze(manifest,split,exposure_paths,output,attest=False):
    path=Path(manifest);data=p0.inventory(read(path));known,hashes=exposures(exposure_paths)
    if split=="blind_test" and (not attest or not hashes):raise ValueError("Blind freeze requires explicit manual exposure audit and exposure manifests")
    rows=[]
    for e in sorted(data["songs"],key=lambda x:x["id"]):
        if e["split"]!=split:continue
        if split=="blind_test" and (e.get("recording_sha256") in known or e.get("status")=="reviewed"):
            raise ValueError("Blind freeze requires unseen recordings and predictions frozen before consensus: "+e["id"])
        report,rpath=exact_report(path.parent,e)
        rows.append(dict(roster(e),report_sha256=sha(rpath),predictions=predictions(report)))
    if not rows:raise ValueError("No recordings in requested split")
    out=dict(version=VERSION,protocol="frozen_rhythm_predictions",split=split,exposure_manifest_sha256=hashes,
             manual_artist_session_audit=bool(attest),methods=list(METHODS),tolerances_ms=[70,250],
             frozen_manifest_sha256=sha(path),recordings=rows,limitation=LIMITATION)
    write(output,out);return out


def write(path,out):
    with Path(path).open("x") as f:json.dump(out,f,indent=2,allow_nan=False)


def score_counts(hits,n,p):
    return dict(tp=hits,fn=n-hits,fp=p-hits,reference=n,predicted=p,
                precision=hits/p if p else None,recall=hits/n if n else None,
                f1=2*hits/(n+p) if n+p else None)


def summarize(items):
    by={}
    for method in METHODS:
        relevant=[r for r in items if r["complete_sam_segments"]]
        stats={}
        for tol in TOLERANCES:
            key=str(round(tol*1000));all_counts=[r["methods"][method][key] for r in relevant]
            s=score_counts(sum(c["tp"] for c in all_counts),sum(c["reference"] for c in all_counts),sum(c["predicted"] for c in all_counts))
            f=[c["f1"] for c in all_counts if c["f1"] is not None]
            s["macro_recording_f1"]=float(np.mean(f)) if f else None
            stats[key]=s
        by[method]=dict(by_tolerance_ms=stats,recordings_with_complete_sam=len(relevant),
                        available_recordings=sum(r["methods"][method]["available"] for r in relevant),
                        nonempty_predictions=sum(r["methods"][method]["250"]["predicted"]>0 for r in relevant))
    n=sum(r["count_segments"] for r in items);covered=sum(r["count_covered"] for r in items);correct=sum(r["count_correct"] for r in items)
    errors=[x for r in items for x in r["tempo_relative_errors"]]
    return dict(recordings=len(items),groups=len({r["group"] for r in items}),sam=by,
                cycle_count=dict(annotated_segments=n,covered=covered,correct=correct,
                                 accuracy=correct/n if n else None,selective_accuracy=correct/covered if covered else None),
                tempo=dict(annotated_segments=sum(r["tempo_segments"] for r in items),covered=len(errors),
                           within_4pct=sum(e<=.04 for e in errors),median_relative_error=float(np.median(errors)) if errors else None),
                cycle_pairs=dict(reference=sum(r["reference_cycles"] for r in items),matched=sum(r["matched_cycles"] for r in items)),
                missing_reference_tasks={"theka":sum(r["theka_segments"] for r in items)==0,
                                         "tali":sum(r["tali_segments"] for r in items)==0,
                                         "khali":sum(r["khali_segments"] for r in items)==0},
                unsupported_prediction_tasks=["theka","tali","khali","section_level_named_taal","laya_category","calibrated_probability"])


def score_record(e,ann,pred):
    segments=ann.get("rhythm_segments",[]);complete=[s for s in segments if "sam_s" in s.get("complete_events",[])]
    row=dict(id=e["id"],domain=e["domain"],group=e["group"],source=pred.get("source"),bundle_sha256=pred.get("bundle_sha256"),complete_sam_segments=len(complete),
             methods={},count_segments=0,count_covered=0,count_correct=0,tempo_segments=0,tempo_relative_errors=[],
             reference_cycles=0,matched_cycles=0,theka_segments=0,tali_segments=0,khali_segments=0)
    for method,m in pred["methods"].items():
        r=dict(available=m["available"],reason=m["reason"])
        for t in TOLERANCES:
            h=n=p=0
            for s in complete:
                a,b=s["start_s"],s["end_s"]
                hh,nn,pp=p0.event_counts(s["sam_s"],[v for v in m["times_s"] if a<=v<b],t);h+=hh;n+=nn;p+=pp
            r[str(round(t*1000))]=score_counts(h,n,p)
        row["methods"][method]=r
    for s in segments:
        row["theka_segments"]+=int("theka" in s);row["tali_segments"]+=int("tali_s" in s.get("complete_events",[]))
        row["khali_segments"]+=int("khali_s" in s.get("complete_events",[]))
        cs=[c for c in pred["cycle_hypotheses"] if s["start_s"]<=c["start_s"]<c["end_s"]<=s["end_s"]]
        if "sam_s" in s.get("complete_events",[]):
            gold=list(zip(s["sam_s"],s["sam_s"][1:]));row["reference_cycles"]+=len(gold)
            # Greedy one-to-one chronological pair matching.
            i=j=0;candidate=sorted((c["start_s"],c["end_s"]) for c in cs)
            while i<len(gold) and j<len(candidate):
                a,b=gold[i];x,y=candidate[j]
                if x<a-.25:j+=1
                elif x>a+.25:i+=1
                elif y<b-.25:j+=1
                elif y>b+.25:i+=1
                else:row["matched_cycles"]+=1;i+=1;j+=1
        count=s.get("matras_per_cycle")
        key="matras_per_minute"
        if count is None and "published_beats_per_cycle" in s:
            count=f'{s["published_beats_per_cycle"]}/{s["subdivisions"]}'
            key={"published_unit":"published_units_per_minute","beat":"beats_per_minute"}.get(s.get("pulse_unit"))
        elif count is not None:count=str(count)
        if count is not None:
            row["count_segments"]+=1
            # Do not equate a matra and native Carnatic published unit count.
            vals=[c["count_hypothesis"] for c in cs if isinstance(c.get("count_hypothesis"),str)
                  and ("/" in c["count_hypothesis"])==("/" in count)]
            if vals:
                row["count_covered"]+=1;mode=Counter(vals).most_common(1)[0][0];row["count_correct"]+=int(mode==count)
        if "bpm" in s:
            row["tempo_segments"]+=1
            vals=[c["native_rate"].get(key) for c in cs if key]
            vals=[v for v in vals if number(v) and v>0] if s.get("pulse_unit") in ("matra","published_unit","beat") and (s.get("pulse_unit")!="beat" or key=="beats_per_minute") else []
            if vals:row["tempo_relative_errors"].append(abs(float(np.median(vals))/s["bpm"]-1))
    return row


def evaluate(gold,frozen):
    path=Path(gold);data=p0.inventory(read(path));f=read(frozen)
    if f.get("version")!=VERSION or f.get("protocol")!="frozen_rhythm_predictions" or f.get("methods")!=list(METHODS) or f.get("tolerances_ms")!=[70,250]:
        raise ValueError("Invalid frozen benchmark")
    split=f["split"]
    if split not in ("diagnostic","blind_test") or (split=="blind_test" and (f.get("manual_artist_session_audit") is not True or not f.get("exposure_manifest_sha256"))):
        raise ValueError("Missing blind benchmark exposure declaration")
    locked={r["id"]:r for r in f["recordings"]}
    if len(locked)!=len(f["recordings"]):raise ValueError("Duplicate frozen id")
    entries={e["id"]:e for e in data["songs"] if e["split"]==split}
    if set(entries)!=set(locked):raise ValueError("Frozen roster changed")
    rows=[];pending=[]
    for k,e in sorted(entries.items()):
        r=locked[k]
        if any(r.get(field)!=value for field,value in roster(e).items()):raise ValueError("Frozen roster changed: "+k)
        report,rpath=exact_report(path.parent,e)
        if sha(rpath)!=r["report_sha256"] or predictions(report)!=r["predictions"]:raise ValueError("Frozen predictions/report changed: "+k)
        if e.get("status")!="reviewed":pending.append(k);continue
        ann=p0.reviewed(e,report)
        if not ann.get("rhythm_segments"):pending.append(k);continue
        rows.append(score_record(e,ann,r["predictions"]))
    return dict(version=VERSION,split=split,frozen_sha256=sha(frozen),gold_sha256=sha(path),
                reviewed=len(rows),pending=pending,by_domain={d:summarize([r for r in rows if r["domain"]==d]) for d in sorted({r["domain"] for r in rows})},
                by_source={s:summarize([r for r in rows if (r["source"] or "missing")==s]) for s in sorted({r["source"] or "missing" for r in rows})},
                by_bundle={s:summarize([r for r in rows if (r["bundle_sha256"] or "missing")==s]) for s in sorted({r["bundle_sha256"] or "missing" for r in rows})},
                overall=summarize(rows),recordings=rows,limitation=LIMITATION)


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    for cmd in ("audit","freeze","evaluate"):
        q=sub.add_parser(cmd);q.add_argument("manifest",type=Path);q.add_argument("-o","--output",type=Path,required=cmd=="freeze")
        if cmd!="evaluate":
            q.add_argument("--split",choices=["blind_test","diagnostic"],default="blind_test")
            q.add_argument("--exposure",action="append",type=Path,default=[])
        if cmd=="freeze":q.add_argument("--attest-exposure-audit",action="store_true")
        if cmd=="evaluate":q.add_argument("--frozen",required=True,type=Path)
    a=p.parse_args()
    try:
        if a.command=="freeze":r=freeze(a.manifest,a.split,a.exposure,a.output,a.attest_exposure_audit)
        elif a.command=="audit":r=audit(a.manifest,a.split,a.exposure)
        else:r=evaluate(a.manifest,a.frozen)
        if a.command!="freeze" and a.output:write(a.output,r)
        else:print(json.dumps(r,indent=2,allow_nan=False))
    except (ValueError,OSError,KeyError,TypeError) as e:p.error(str(e))


if __name__=="__main__":main()
