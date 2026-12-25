"""Joint Sa/raga hypotheses using measured sources, not a calibrated posterior."""
import numpy as np
from .melody import melody, tonic_candidates
from .musical import hypotheses, enrich_melody, PITCH_NAMES
from .raga_model import load_model, recording_features, rank_features

# Source reliability priors; HPSS bands are correlated proxies, not independent stems.
SOURCE_WEIGHTS = {"melody": 1., "bass": .95, "accompaniment": 1.2,
                  "low_band_proxy": .18, "upper_band_proxy": .18}

def folded(hz):
    return float(110*2**(np.log2(hz/110)%1))

def cents_distance(a,b):
    return float(abs((1200*np.log2(a/b)+600)%1200-600))

def pitch_class(hz):
    return int(round(69+12*np.log2(hz/440)))%12

def source_profiles(hz, evidence):
    voiced=hz[hz>0]
    sources=dict(evidence or {})
    sources["melody"]=dict(coverage=len(voiced)/len(hz),candidates=tonic_candidates(voiced))
    result={}
    for name,prior in SOURCE_WEIGHTS.items():
        data=sources.get(name) or {}
        candidates={}
        for c in data.get("candidates",[]):
            f,s=c["hz"],c["relative_support"]
            if not np.isfinite(f) or f<=0 or not np.isfinite(s) or not 0<=s<=1:continue
            pc=pitch_class(f)
            if pc not in candidates or s>candidates[pc][1]:candidates[pc]=(folded(f),s)
        coverage=data.get("coverage",0)
        if candidates and np.isfinite(coverage) and coverage>=.05:
            result[name]=(prior*min(1.,coverage/.25),candidates)
    return result

def joint_tonic(hz, evidence=None, harmony=None, model_path=None, *, loaded_model=None, tonic_ranker=None):
    """Score all twelve chromatic tonic classes with measured tuning.

    The absolute label is only a pitch-class label. Frequencies are folded
    into [110,220); user-supplied Sa can specify a different octave.
    Source support from truncated lists is a lower-bound proxy; absent
    candidates do not imply a note was absent from the recording.
    """
    hz=np.asarray(hz,dtype=float)
    if hz.ndim!=1 or not np.isfinite(hz).all() or np.any(hz<0):
        raise ValueError("Expected finite nonnegative pitch contour")
    good=hz[hz>0]
    result=dict(method="joint_source_grammar_sequence_v1",status="insufficient_pitch",
        selected_sa_hz=None,confirmed=False,candidates=[],margin=None,
        limitation="Heuristic scores, not probabilities; no universal tonic or raga confirmation. All 12 pitch classes are evaluated.")
    if len(good)<max(100,.08*len(hz)):return result
    sources=source_profiles(hz,evidence)
    total=sum(w for w,_ in sources.values())
    # Global residual from A440; allows non-concert tuning without snapping
    # each candidate to the nearest equal-tempered note.
    semis=69+12*np.log2(good/440)
    tuning=float(np.angle(np.mean(np.exp(2j*np.pi*semis)))/(2*np.pi))
    loaded=loaded_model if loaded_model is not None else load_model(model_path) if model_path else None
    chroma=(harmony or {}).get("chroma",{})
    has_chroma=bool(chroma and max(chroma.values())>0)
    harmony_weight=(.15 if (harmony or {}).get("source")=="accompaniment_stem" else .06) if has_chroma else 0.
    times=.04+np.arange(len(hz))*.01
    tonic_p=None;tonic_weight=0.;ranker_version=None
    if tonic_ranker:
        from .tonic_model import load,rank
        trained=load(tonic_ranker)
        ranker_version=trained[0].get("version")
        tonic_p=rank(hz[::2],trained)
        if tonic_p is not None:
            tonic_weight=trained[0]["fusion_weight"]
            if any(n in sources for n in ("bass","accompaniment")):
                tonic_weight=min(.15,tonic_weight) # preserve independent stem cues
    rows=[]
    for pc,name in enumerate(PITCH_NAMES):
        base=440*2**(((pc-9+6)%12-6+tuning)/12)
        anchors=[(w*s,f) for w,cs in sources.values() if pc in cs for f,s in [cs[pc]] if s>0]
        if anchors:
            # Circular mean around class center avoids octave-boundary errors.
            anchor=folded(base)
            shift=sum(w*((1200*np.log2(f/anchor)+600)%1200-600) for w,f in anchors)/sum(w for w,_ in anchors)
            sa=folded(anchor*2**(shift/1200))
        else:sa=folded(base)
        components={n:round(cs.get(pc,(None,0))[1],4) for n,(w,cs) in sources.items()}
        source_score=sum(w*components[n] for n,(w,_) in sources.items())/(total or 1)
        chroma_score=(.75*chroma.get(name,0)+.25*chroma.get(PITCH_NAMES[(pc+7)%12],0))/max(chroma.values()) if has_chroma else 0.
        tonal=(source_score+harmony_weight*chroma_score)/(1+harmony_weight)
        m=melody(hz,sa,match_ragas=False)
        ranked=hypotheses(m,fast=True)
        grammar=ranked[0]["heuristic_rank_score"] if ranked else 0.
        if len(m["swara_fraction"])<5:grammar=0.
        lr=[];sequence=0.
        if loaded is not None:
            f,_=recording_features(times,hz,sa)
            if f is not None:
                lr=rank_features(f,loaded)
                uniform=1/len(loaded[0]["labels"])
                p=lr[0]["score"]
                sequence=max(0.,(p-uniform)/(p+uniform))
        score=.8*tonal+(.15 if loaded else .20)*grammar+(.05*sequence if loaded else 0.)
        if tonic_p is not None:
            score=(1-tonic_weight)*score+tonic_weight*float(tonic_p[pc]/tonic_p.max())
        rows.append(dict(tonic_ranker_score=round(float(tonic_p[pc]),6) if tonic_p is not None else None,sa_hz=round(sa,3),pitch_class=name,score=round(score,5),
            source_support=round(source_score,4),source_components=components,
            chroma_support=round(chroma_score,4) if has_chroma else None,
            grammar_score=round(grammar,4),sequence_support=round(sequence,4) if loaded else None,
            raga_hypotheses=[dict(name=r["name"],score=r["heuristic_rank_score"],
                phrase_hits=r["phrase_evidence"]["exact_count"],scale=r["scale"]) for r in ranked[:5]],
            scale_hypotheses=[dict(name=r["name"],**r["scale"]) for r in sorted(ranked,key=lambda r:(-r["scale"]["duration_fit"],-r["scale"]["degree_support"]))[:4]],
            learned_ragas=lr[:5]))
    rows.sort(key=lambda r:-r["score"])
    top=rows[0];margin=top["score"]-rows[1]["score"]
    status="estimated" if margin>=.075 and top["source_support"]>=.4 else "ambiguous"
    result.update(status=status,selected_sa_hz=top["sa_hz"],margin=round(margin,5),
        candidates=rows,source_weights={n:round(w,4) for n,(w,_) in sources.items()},
        independent_stem_sources=[n for n in sources if n in ("bass","accompaniment")],
        legacy_melody_candidates=tonic_candidates(good),tonic_ranker_used=bool(tonic_p is not None),tonic_ranker_version=ranker_version,tonic_ranker_weight=tonic_weight,model_used=bool(loaded),score_weights=dict(tonal=.8,grammar=.15 if loaded else .2,sequence=.05 if loaded else 0.))
    return result

def interpret_tonic(hz, sa_hz=None, *, evidence=None, harmony=None, strategy="joint", model_path=None, tonic_ranker=None):
    if strategy not in ("joint","melody"):raise ValueError("Unknown tonic strategy")
    if sa_hz is not None or strategy=="melody":
        m=enrich_melody(melody(hz,sa_hz),hz,alternatives=True)
        if sa_hz is not None:m["tonic_estimation"]=dict(method="manual_override",status="manual",confirmed=False,selected_sa_hz=sa_hz)
    else:
        joint=joint_tonic(hz,evidence,harmony,model_path,tonic_ranker=tonic_ranker)
        sa=joint["selected_sa_hz"]
        m=enrich_melody(melody(hz,sa),hz,alternatives=False)
        m["tonic_estimation"]=joint
        if sa:
            m["sa_source"]="estimated_joint"
            m["tonic_candidates"]=[dict(hz=r["sa_hz"],relative_support=round(r["score"]/max(joint["candidates"][0]["score"],1e-9),3))
                for r in joint["candidates"]]
            m["alternative_sa_hz"]=joint["candidates"][1]["sa_hz"]
            m["alternative_tonic_scale_evidence"]=[dict(sa_hz=r["sa_hz"],pitch_class=r["pitch_class"],
                relative_support=c["relative_support"],scale_hypotheses=r["scale_hypotheses"])
                for r,c in zip(joint["candidates"],m["tonic_candidates"])]
    if evidence is not None:m["tonic_evidence"]=evidence
    return m
