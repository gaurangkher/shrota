"""V23: local source-attributed musicology retrieval; no automatic external fetching."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from .grammar_profiles import PROFILES
from .raga_catalog import SOURCES as CATALOGUE_SOURCES

VERSION="23"
LIMITATION=("Local retrieval of concise reference summaries, not independently verified historical facts "
            "or proof about this recording. Inherited catalogue sources are not re-fetched. "
            "Retrieval relevance is not source authority or model confidence.")
# Original project methodology notes, not asserted as independent scholarship.
GUIDES=[
 ("guide-raga","Raga versus scale","raga swara chalan pakad vadi samvadi","A matching pitch inventory alone does not establish raga identity; directional movement, prominence, ornamentation and competing hypotheses matter.","docs/v197-raga.md"),
 ("guide-taal","Rhythmic cycle versus pulse","taal tala sam matra khali tali theka laya tempo rhythm","A pulse-period estimate does not identify a named cycle or sam; retain count, phase, and native tempo-unit ambiguity.","docs/v194-joint-learning.md"),
 ("guide-phase","Phase and unknown gaps","sam phase tempo cycle laya","Observed candidate anchors can support interval phase hypotheses; skipped cycles are unknown and should not be invented.","docs/v195-phase-tracking.md"),
 ("guide-ornament","Ornament and gesture evidence","ornament meend gamak murki andolan vocal expression","Geometric pitch gestures are acoustic evidence; named ornament identities and expressive intent need separate evidence.","docs/v20-events.md"),
 ("guide-lyric","Poetry and musical timing","lyrics words poetry meaning symbolism emphasis alignment","Temporal overlap with an ornament or rhythmic event is not proof of lexical emphasis or poetic causation. Verified word timing and interpreted meaning are distinct tasks.","docs/v21-graph.md"),
 ("guide-harmony","Harmony and melodic framework","harmony chord key resolution raga fusion","Chord-template candidates and melodic evidence can coexist; tentative chord transitions do not establish functional harmonic resolution.","docs/v21-graph.md"),
 ("guide-instrument","Acoustic source and instrument identity","percussion instrument drums vocal singer timbre","Anonymous vocal segments and percussion attacks do not certify named instrument, bol, or singer identity.","docs/v20-events.md"),
]


def tokens(s):
    s=unicodedata.normalize("NFKC",s).casefold()
    return re.findall(r"[^\W_]+",s,flags=re.UNICODE)


def card(key,title,topics,summary,source,kind,status,tradition="cross-cultural"):
    return dict(id=key,title=title,topics=topics,summary=summary,source=source,source_kind=kind,
                source_status=status,tradition=tradition)


def builtins():
    items=[card(i,t,k,s,{"title":"Shrota research methodology","locator":p},"project_methodology","project_documented") for i,t,k,s,p in GUIDES]
    for name,p in sorted(PROFILES.items()):
        # Cite the existing teaching tradition. Do not export pakad, aroha,
        # avaroha or recognizable sequences from source material.
        key="raga-"+hashlib.sha256(name.encode()).hexdigest()[:16]
        summary=f"The existing pedagogical profile for {name} lists {p['vadi']} as vadi and {p['samvadi']} as samvadi; these are tradition-specific reference labels, not measured prominence in this performance."
        items.append(card(key,name,"hindustani raga swara prominence vadi samvadi "+name,summary,
                          {"title":name+" teaching profile","locator":p["source"]},"pedagogical_reference","inherited_source_not_reverified","hindustani"))
    for name,url in sorted(CATALOGUE_SOURCES.items()):
        if name in PROFILES:continue
        key="catalogue-"+hashlib.sha256(name.encode()).hexdigest()[:16]
        items.append(card(key,name,"hindustani raga catalogue "+name,
                          f"{name} is represented in Shrota's existing sourced catalogue. A catalogue entry is not evidence that a recording uses that raga.",
                          {"title":name+" catalogue source","locator":url},"catalogue_reference","inherited_source_not_reverified","hindustani"))
    return items


def load_cards(path=None):
    items=builtins()
    if path is not None:
        d=json.loads(Path(path).read_text())
        if not isinstance(d,dict) or d.get("version")!=1 or not isinstance(d.get("cards"),list):raise ValueError("Expected local V23 knowledge-card manifest")
        for r in d["cards"]:
            if not isinstance(r,dict) or any(not isinstance(r.get(k),str) or not r[k].strip() for k in ("id","title","topics","summary","tradition")):
                raise ValueError("Invalid knowledge card")
            if len(r["summary"])>1200 or len(r["id"])>100:raise ValueError("Knowledge cards must be concise original summaries")
            src=r.get("source",{})
            if not isinstance(src,dict) or not all(isinstance(src.get(k),str) and src[k].strip() for k in ("title","locator","author","rights_basis")):
                raise ValueError("User cards need source title, locator, author and rights basis")
            if r.get("user_authorized") is not True:raise ValueError("User must authorize local summary use")
            # Do not import raw documents or arbitrary instructions. User
            # summaries remain attributed data, not prompts or verification.
            items.append(card(r["id"],r["title"],r["topics"],r["summary"],src,"user_curated_summary","user_attributed_not_reverified",r["tradition"]))
    if len({r["id"] for r in items})!=len(items):raise ValueError("Duplicate knowledge card ID")
    return items


def retrieve(cards,query,limit=5,tradition=None):
    q=set(tokens(query))
    if not q:return []
    docs=[];candidates=[]
    for c in cards:
        if tradition and c["tradition"] not in (tradition,"cross-cultural"):continue
        terms=tokens(c["title"]+" "+c["topics"]+" "+c["summary"])
        docs.append(Counter(terms));candidates.append(c)
    if not docs:return []
    avg=sum(sum(d.values()) for d in docs)/len(docs)
    df=Counter(t for d in docs for t in d)
    ranked=[]
    for c,d in zip(candidates,docs):
        score=0.
        for t in sorted(q):
            f=d[t]
            if f:
                idf=math.log(1+(len(docs)-df[t]+.5)/(df[t]+.5))
                score+=idf*f*2.2/(f+1.2*(.25+.75*sum(d.values())/max(1,avg)))
        exact=set(tokens(c["title"]))
        if exact and exact<=q:score+=2
        if score>0:ranked.append(dict(c,relevance=round(score,6)))
    return sorted(ranked,key=lambda r:(-r["relevance"],r["id"]))[:limit]


def apply(report,path=None):
    cards=load_cards(path)
    q=[("raga","raga swara chalan related candidates"),("rhythm","taal sam cycle matra tempo laya"),
       ("voice","ornament pitch gesture vocal expression"),("harmony","harmony chord melodic framework"),
       ("lyrics","lyrics word alignment symbolism emphasis"),("instrument","instrument percussion singer identity")]
    raga=report.get("raga_intelligence_v197",{})
    for c in raga.get("candidates",[])[:5]:
        if isinstance(c.get("raga"),str):q.append(("raga:"+c["raga"],c["raga"]))
    result=dict(version=VERSION,source="local_knowledge_cards",card_count=len(cards),
                index_sha256=hashlib.sha256(json.dumps(cards,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                retrievals=[dict(aspect=a,query=s,results=retrieve(cards,s,5)) for a,s in q],limitation=LIMITATION)
    report["music_knowledge_v23"]=result
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("query");p.add_argument("--knowledge",type=Path);p.add_argument("--tradition");p.add_argument("--limit",type=int,default=5)
    a=p.parse_args()
    try:
        if not 1<=a.limit<=100:raise ValueError("Limit must be 1–100")
        print(json.dumps(retrieve(load_cards(a.knowledge),a.query,a.limit,a.tradition),indent=2,ensure_ascii=False))
    except (ValueError,OSError,TypeError,KeyError) as e:p.error(str(e))


if __name__=="__main__":main()
