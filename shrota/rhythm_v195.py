"""V19.5: explicit research-only hybrid phase evidence for existing analysis reports."""
import math
from pathlib import Path

import numpy as np

from . import phase_tracker as phase, sam_model as sam, cycle_embedding as emb, taal_model as taal
from .provenance import sha256_file
from .rhythm_joint import relation

LIMITATION=phase.LIMITATION+" Parallel research evidence only; never overwrites the default acoustic rhythmic diagnosis."


def verify_bundle(path):
    path=Path(path)
    b=sam.read(path)
    if (b.get("version")!="19.5" or b.get("research_only") is not True or b.get("license")!=sam.LICENSE or
        b.get("culture") not in ("hindustani","carnatic") or b.get("validation_selected_method") not in ("phase","sam_only")):
        raise ValueError("Expected V19.5 research-only bundle")
    if set(b["models"])!={"sam_manifest","sam_weights","embedding","taal"}:
        raise ValueError("Incomplete V19.5 model bundle")
    files={}
    for k,v in b["models"].items():
        f=sam.local(path.parent.resolve(),v["file"])
        if sha256_file(f)!=v["sha256"]:raise ValueError("V19.5 model fingerprint mismatch: "+k)
        files[k]=f
    sm,cm,tm=(sam.read(files[k]) for k in ("sam_manifest","embedding","taal"))
    for m,version in ((sm,1),(cm,"19.3b"),(tm,"19.3")):
        if (m.get("version")!=version or m.get("research_only") is not True or m.get("license")!=sam.LICENSE or
            any(m.get(k)!=b.get(k) for k in ("culture","source","manifest_sha256"))):
            raise ValueError("V19.5 model cohort mismatch")
    if sm["weights_sha256"]!=b["models"]["sam_weights"]["sha256"] or sm["validation"]["learned"]["threshold"]!=b["sam_threshold"]:
        raise ValueError("Invalid frozen sam model")
    p=np.asarray(b["period_prior"],dtype=float)
    if (b["period_grid"]!=phase.PERIODS.tolist() or p.shape!=phase.PERIODS.shape or not np.isfinite(p).all() or
        np.any(p<0) or np.any(p>1) or tuple(b["config"]) not in phase.CONFIGS):
        raise ValueError("Invalid phase configuration")
    return b,files,cm,tm


def sustained_changes(cycles):
    """Require neighboring one-cycle intervals, not a single noisy period."""
    changes=[]
    for i in range(2,len(cycles)-1):
        a,b,c,d=cycles[i-2:i+2]
        if len({v["chain"] for v in (a,b,c,d)})!=1 or any(v["end"]!=w["start"] for v,w in ((a,b),(b,c),(c,d))):
            continue
        left=[a["period_s"],b["period_s"]];right=[c["period_s"],d["period_s"]]
        if max(left)/min(left)>1.07 or max(right)/min(right)>1.07:continue
        old,new=float(np.median(left)),float(np.median(right))
        if a["count"]==b["count"]==c["count"]==d["count"] and abs(math.log(new/old))>=math.log(1.10):
            kind="possible_cycle_tempo_change"
        elif a["count"]==b["count"] and c["count"]==d["count"] and a["count"]!=c["count"]:
            kind="possible_counting_change"
        else:continue
        changes.append(dict(time_s=round(sam.FIRST+c["start"]*sam.CLOCK,3),kind=kind,
                            previous_count=b["count"],next_count=c["count"],previous_period_s=old,
                            next_period_s=new,confirmed=False))
    return changes


def corroboration(cycle,windows):
    a=sam.FIRST+cycle["start"]*sam.CLOCK;b=sam.FIRST+cycle["end"]*sam.CLOCK
    same=related=overlap=0
    for w in windows:
        if w["end_s"]<=a or w["start_s"]>=b:continue
        overlap+=1
        relations=[relation(float(c["period_s"]),cycle["period_s"],integers=True) for c in w.get("cycles",[])]
        same+=any(r and r[0]=="same" for r in relations)
        related+=any(r and r[0]=="related_level" for r in relations)
    return dict(overlapping_windows=overlap,matching_period_windows=same,related_level_windows=related,
                independent_confirmation=False)


def apply(report,bundle_path,*,allow_research_only=False,threads=4):
    if not allow_research_only:raise ValueError("Explicit local research authorization required")
    b,files,cm,tm=verify_bundle(bundle_path)
    evidence=report.get("percussion_v19",{})
    result=dict(version="19.5",research_only=True,license=sam.LICENSE,culture=b["culture"],
                training_source=b["source"],observed_source=evidence.get("source"),
                bundle_sha256=sha256_file(bundle_path),model_fingerprints=b["models"],
                validation_selected_method=b["validation_selected_method"],sam_confirmed=False,taal_confirmed=False,
                laya_confirmed=False,limitation=LIMITATION)
    if evidence.get("source")!=b["source"]:
        result.update(status="abstained_source_mismatch",phase_chains=[],cycle_hypotheses=[],named_taal_hypotheses=[])
    elif "onset_flux" not in evidence:
        result.update(status="abstained_missing_onset_features",phase_chains=[],cycle_hypotheses=[],named_taal_hypotheses=[])
    else:
        clock=evidence["onset_clock"];x=np.asarray(evidence["onset_flux"],dtype=np.float32)
        if not len(x):x=x.reshape(0,6)
        if (clock.get("first_s")!=sam.FIRST or clock.get("hop_s")!=sam.CLOCK or
            clock.get("bands_hz")!=[list(v) for v in sam.BANDS] or x.shape!=(clock.get("frames"),6) or
            not np.isfinite(x).all() or np.any(x<0)):
            raise ValueError("Invalid V19 onset clock/features")
        if len(x)<2000 or not np.any(x):
            result.update(status="abstained_insufficient_acoustic_evidence",phase_chains=[],cycle_hypotheses=[],named_taal_hypotheses=[])
        else:
            torch=sam.setup(19,threads);net=sam.network()
            net.load_state_dict(torch.load(files["sam_weights"],map_location="cpu",weights_only=True))
            scores=sam.predict(net,sam.normalize(x))
            names=taal.infer_recording(x,tm,culture=b["culture"],source=b["source"])["candidates"]
            q=phase.prepare(x,scores,cm,names)
            chains=phase.track(x,scores,cm,names,np.asarray(b["period_prior"]),b["sam_threshold"],b["config"],q)
            cycles=phase.infer_counts(q[0],chains,cm,names,b["culture"])
            windows=report.get("rhythmic_structure",{}).get("joint_windows",[])
            result.update(status="parallel_phase_hypotheses" if chains else "abstained_no_supported_phase_chain",
                          standalone_sam_candidates_s=[round(sam.FIRST+i*sam.CLOCK,3) for i in sam.peaks(scores,b["sam_threshold"])],
                          phase_chains=[dict(observed_anchors_s=[round(sam.FIRST+i*sam.CLOCK,3) for i,_ in chain],
                                             period_state_s=[round(p,3) for _,p in chain],
                                             unknown_gaps=[dict(start_s=round(sam.FIRST+a*sam.CLOCK,3),end_s=round(sam.FIRST+d*sam.CLOCK,3))
                                                           for (a,_),(d,p) in zip(chain,chain[1:]) if abs((d-a)*sam.CLOCK/p-1)>.16])
                                        for chain in chains],
                          cycle_hypotheses=[dict(start_s=round(sam.FIRST+c["start"]*sam.CLOCK,3),
                                                 end_s=round(sam.FIRST+c["end"]*sam.CLOCK,3),phase_start=0.,phase_end=1.,
                                                 phase_interpolation="linear_only_between_observed_candidate_boundaries",
                                                 count_hypothesis=c["count"],period_s=c["period_s"],native_rate=c["native_rate"],
                                                 heuristic_corroboration=corroboration(c,windows),confirmed=False)
                                            for c in cycles],
                          named_taal_hypotheses=names,
                          phase_compatible_names=sorted(joint_names(names,cycles,cm)),
                          tempo_changes=sustained_changes(cycles),
                          hybrid_policy="preserve_v191a_and_legacy; no confirmation or automatic ranking override")
    verify_bundle(bundle_path)
    if sha256_file(bundle_path)!=result["bundle_sha256"]:raise ValueError("V19.5 bundle changed during analysis")
    report["rhythm_v195"]=result
    return result


def joint_names(names,cycles,cm):
    from .joint_learned import names_from_intervals
    return names_from_intervals(names,[(v["start"],v["end"],v["count"]) for v in cycles],cm)
