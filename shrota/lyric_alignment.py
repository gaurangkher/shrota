"""V22: import exact-rendition word timing and propose reviewable vocal-time alignment."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from .provenance import sha256_file

VERSION="22"
ID=re.compile(r"^[A-Za-z0-9_-]{1,80}$")
HASH=re.compile(r"^[a-fA-F0-9]{64}$")
LIMITATIONS=["Only user-supplied lyric material is accepted; no lyric fetching or transcription.",
             "Proposals distribute explicit token weights across acoustic vocal proxies; they are not phonetic forced alignment or verified word timing.",
             "Reviewed timing relies on the supplied human attestation, not independent verification by Shrota.",
             "Words and lyric text are not copied into the report; retain the private sidecar for interpretation. Timing overlap does not prove emphasis or intent."]


def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)


def interval(a,b,duration):
    return finite(a) and finite(b) and 0<=a<b<=duration


def vocal_spans(report,a,b):
    spans=[]
    for v in report.get("vocalists",{}).get("segments",[]):
        x,y=v.get("start_s"),v.get("end_s")
        if not finite(x) or not finite(y) or max(a,x)>=min(b,y):continue
        spans.append((max(a,x),min(b,y)))
    merged=[]
    for x,y in sorted(spans):
        if merged and x<=merged[-1][1]:merged[-1]=(merged[-1][0],max(y,merged[-1][1]))
        else:merged.append((x,y))
    return merged


def allocate(spans,weights):
    """Allocate cumulative voiced duration monotonically. No extrapolation into silence."""
    total=sum(b-a for a,b in spans)
    if not total:return []
    cumulative=[0.]
    for a,b in spans:cumulative.append(cumulative[-1]+b-a)
    def time_at(v,end=False):
        for i,(a,b) in enumerate(spans):
            if v<cumulative[i+1]-1e-9 or (end and v<=cumulative[i+1]+1e-9) or i==len(spans)-1:
                return min(b,a+max(0,v-cumulative[i]))
    cuts=[0.]
    for w in weights:cuts.append(cuts[-1]+w/sum(weights)*total)
    return [(time_at(x),time_at(y,True)) for x,y in zip(cuts,cuts[1:])]


def build(report,sidecar=None,sidecar_sha256=None):
    duration=report.get("duration_s",0);recording_sha=report.get("source_sha256")
    base=dict(version=VERSION,source="user_provided",recording_sha256=recording_sha,sidecar_sha256=sidecar_sha256,
              status="no_user_supplied_lyrics",spans=[],lines=[],reviewed_word_count=0,
              proposed_word_count=0,unverified_word_count=0,limitations=LIMITATIONS)
    if sidecar is None:return base
    if not finite(duration) or duration<=0 or not isinstance(recording_sha,str) or not HASH.fullmatch(recording_sha):
        raise ValueError("V22 needs a positive duration and exact recording SHA-256")
    if not isinstance(sidecar,dict) or sidecar.get("version")!=1 or sidecar.get("source")!="user_provided" or sidecar.get("recording_sha256")!=recording_sha:
        raise ValueError("Lyric sidecar must be user-provided and match exact recording SHA-256")
    if not isinstance(sidecar.get("lines"),list):raise ValueError("Expected lyric lines")
    review=sidecar.get("review",{})
    attested=(isinstance(review,dict) and review.get("independent_listening") is True and
              isinstance(review.get("reviewer"),str) and bool(review["reviewer"].strip()) and
              isinstance(review.get("method"),str) and bool(review["method"].strip()))
    seen=set();last=0;tokens_seen=set()
    for i,line in enumerate(sidecar["lines"]):
        if not isinstance(line,dict):raise ValueError("Invalid lyric line")
        key=line.get("id",f"line-{i+1}");a,b=line.get("start_s"),line.get("end_s")
        if not isinstance(key,str) or not ID.fullmatch(key) or key in seen or not interval(a,b,duration) or a<last:
            raise ValueError("Lyric lines must have unique safe IDs and ordered in-recording intervals")
        seen.add(key);last=b
        tokens=line.get("tokens")
        if not isinstance(tokens,list) or not tokens or len(tokens)>500:raise ValueError("Each line needs 1–500 user-supplied tokens")
        ids=[];weights=[];timed=[]
        for j,w in enumerate(tokens):
            if not isinstance(w,dict):raise ValueError("Invalid lyric token")
            # IDs are opaque; optional text is used only for input validation, not emitted.
            ident=w.get("id",f"{key}-w{j+1}")
            if not isinstance(ident,str) or not ID.fullmatch(ident) or ident in tokens_seen:raise ValueError("Duplicate or invalid token ID")
            tokens_seen.add(ident);ids.append(ident)
            if "text" in w and (not isinstance(w["text"],str) or not w["text"].strip()):raise ValueError("Invalid supplied token text")
            z=w.get("syllables",1)
            if type(z) is not int or not 1<=z<=30:raise ValueError("Syllable weights must be positive integers")
            weights.append(z);timed.append("start_s" in w or "end_s" in w)
        # Avoid a falsely precise interpolation through partially timed words.
        if any(timed) and not all(timed):raise ValueError("Use wholly timed or wholly untimed lines")
        active=vocal_spans(report,a,b);coverage=sum(y-x for x,y in active)/(b-a)
        if all(timed):
            proposed=[];previous=a
            for w in tokens:
                start,end=w.get("start_s"),w.get("end_s")
                if not interval(start,end,duration) or not a<=previous<=start<end<=b:raise ValueError("Invalid ordered token timing")
                proposed.append((start,end));previous=end
            method="human_supplied_timing"
        else:
            # Not a vocal recognition model. Require meaningful proxy coverage
            # and enough active time for the proposed token count.
            proposed=allocate(active,weights) if coverage>=.3 and sum(y-x for x,y in active)>=.08*len(tokens) else []
            method="vocal_proxy_weighted_proposal"
        base["lines"].append(dict(line_id=key,start_s=a,end_s=b,token_count=len(tokens),vocal_proxy_coverage=round(coverage,4),
                                  status="timed" if proposed and all(timed) else "proposed" if proposed else "abstained_insufficient_vocal_proxy"))
        for j,(start,end) in enumerate(proposed):
            if not interval(start,end,duration):continue
            verified=bool(all(timed) and attested and tokens[j].get("reviewed") is True)
            provenance=dict(source="user_provided",recording_sha256=recording_sha,timing_verified=verified,reviewed=verified,
                            sidecar_sha256=sidecar_sha256,method=method)
            if verified:provenance.update(reviewer=review["reviewer"],review_method=review["method"])
            base["spans"].append(dict(token_id=ids[j],line_id=key,start_s=float(start),end_s=float(end),
                                      status="reviewed_timing" if verified else "unverified_timing" if all(timed) else "proposal",
                                      provenance=provenance))
    base["status"]="reviewed_and_or_proposed" if base["spans"] else "abstained_no_supported_timing"
    base["reviewed_word_count"]=sum(v["status"]=="reviewed_timing" for v in base["spans"])
    base["proposed_word_count"]=sum(v["status"]=="proposal" for v in base["spans"])
    base["unverified_word_count"]=sum(v["status"]=="unverified_timing" for v in base["spans"])
    return base


def apply(report,path=None):
    if path is None:
        # Reuse only the existing supplied sidecar projection when the
        # recording fingerprint still matches. Never silently inherit across renditions.
        prior=report.get("lyric_alignment_v22")
        if isinstance(prior,dict) and prior.get("version")==VERSION and prior.get("recording_sha256")==report.get("source_sha256"):
            return prior
        result=build(report)
    else:
        path=Path(path);result=build(report,json.loads(path.read_text()),sha256_file(path))
    report["lyric_alignment_v22"]=result
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("report",type=Path);p.add_argument("--lyrics",required=True,type=Path);p.add_argument("-o","--output",required=True,type=Path)
    a=p.parse_args()
    try:
        r=json.loads(a.report.read_text());apply(r,a.lyrics)
        with a.output.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    except (ValueError,OSError,KeyError,TypeError) as e:p.error(str(e))


if __name__=="__main__":main()
