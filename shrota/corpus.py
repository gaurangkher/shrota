"""Import CompMusic HMD features; optional selective HTTP range retrieval."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
from tempfile import TemporaryDirectory
import zipfile
import numpy as np

URL="https://zenodo.org/api/records/7278506/files/Indian%20Art%20Music%20Raga%20Recognition%20Dataset%20%28features%29.zip/content"
SIZE=3612501746
DOI="10.5281/zenodo.7278506"
BASE="RagaDataset/Hindustani/"
NAMES={"Darbāri":"Darbari Kanada","Bāgēśrī":"Bageshri","Mālkauns":"Malkauns","Bhūp":"Bhoopali",
       "Bhairav":"Bhairav","Dēś":"Desh","Yaman kalyāṇ":"Yaman Kalyan","Bihāg":"Bihag",
       "Ahira bhairav":"Ahir Bhairav","Alahaiyā bilāval":"Alhaiya Bilawal","Bairāgi":"Bairagi",
       "Basant":"Basant","Bilāsakhānī tōḍī":"Bilaskhani Todi","Gauḍ malhār":"Gaud Malhar",
       "Hamsadhvāni":"Hamsadhwani","Jōg":"Jog","Khamāj":"Khamaj","Kēdār":"Kedar","Lalit":"Lalit",
       "Madhukauns":"Madhukauns","Madhuvanti":"Madhuvanti","Miyān malhār":"Miyan Malhar",
       "Mārvā":"Marwa","Mārūbihāg":"Maru Bihag","Puriyā dhanaśrī":"Puriya Dhanashree",
       "Rāgēśrī":"Rageshri","Tōḍī":"Todi","Ābhōgī":"Abhogi","Śrī":"Shree","Śuddh sāraṅg":"Shuddh Sarang"}

def balanced_split(rows,seed=17,limit=None,allow_missing_validation=False):
    """Global artist-disjoint folds; optionally document classes with no validation artist."""
    labels=sorted({r["raga"] for r in rows}); groups=sorted({r["artist"] for r in rows})
    if len(labels)<2:raise ValueError("Need at least two classes")
    li={l:i for i,l in enumerate(labels)};gi={g:i for i,g in enumerate(groups)}
    matrix=np.zeros((len(labels),len(groups)),dtype=int)
    for r in rows:matrix[li[r["raga"]],gi[r["artist"]]]+=1
    group_counts=(matrix>0).sum(axis=1)
    if np.any(group_counts<(2 if allow_missing_validation else 3)):
        raise ValueError("Too few distinct artist groups")
    require_validation=group_counts>=3
    rng=random.Random(seed); best=None
    for _ in range(16000):
        perm=list(range(len(groups)));rng.shuffle(perm)
        n=len(perm);cut1=max(1,round(.6*n));cut2=min(n-1,max(cut1+1,round(.8*n)))
        partitions=[perm[:cut1],perm[cut1:cut2],perm[cut2:]]
        counts=np.stack([matrix[:,part].sum(axis=1) for part in partitions],axis=1)
        if np.any(counts[:,0]<2) or np.any(counts[:,2]==0) or np.any(counts[require_validation,1]==0):continue
        loss=float(np.sum((counts/counts.sum(axis=1,keepdims=True)-[.6,.2,.2])**2))
        if best is None or loss<best[0]:best=(loss,partitions)
    if best is None:
        # A large number of simultaneous class constraints is hard to satisfy
        # by random permutations. Solve the assignment as integer feasibility.
        try:
            from scipy.optimize import milp, Bounds, LinearConstraint
        except ImportError as exc:
            raise ValueError("Install scipy for constrained multi-class artist splitting") from exc
        n=len(groups);dim=n*3
        constraints=[];lower=[];upper=[]
        for i in range(n):
            v=np.zeros(dim);v[i*3:i*3+3]=1
            constraints.append(v);lower.append(1);upper.append(1)
        for i in range(len(labels)):
            for j in range(3):
                v=np.zeros(dim);v[j::3]=matrix[i]
                constraints.append(v);lower.append((2,1 if require_validation[i] else 0,1)[j]);upper.append(np.inf)
        # Avoid degenerate folds; all labels must be represented in train/test.
        for j,frac in enumerate((.6,.2,.2)):
            v=np.zeros(dim);v[j::3]=matrix.sum(axis=0)
            constraints.append(v);lower.append(matrix.sum()*max(.05,frac-.12));upper.append(matrix.sum()*(frac+.12))
        sol=milp(np.array([rng.random()*.001 for _ in range(dim)]),integrality=np.ones(dim),
                 bounds=Bounds(np.zeros(dim),np.ones(dim)),
                 constraints=LinearConstraint(np.array(constraints),lower,upper),options={"time_limit":20})
        if sol.x is None:raise ValueError("Could not construct balanced artist-disjoint folds; choose other classes")
        assign=np.rint(sol.x).astype(int).reshape(n,3)
        if np.any(assign.sum(axis=1)!=1):raise ValueError("Non-integral split")
        counts=matrix@assign
        if np.any(counts[:,0]<2) or np.any(counts[:,2]<1) or np.any(counts[require_validation,1]<1):
            raise ValueError("Invalid split returned")
        best=(0,[np.flatnonzero(assign[:,j]).tolist() for j in range(3)])
    split={groups[i]:s for s,part in zip(("train","validation","test"),best[1]) for i in part}
    selected=[];usage={}
    for l in labels:
        for s in ("train","validation","test"):
            pool=sorted([r for r in rows if r["raga"]==l and split[r["artist"]]==s],key=lambda r:r["id"])
            rng.shuffle(pool)
            cap={"train":max(2,limit-2),"validation":1,"test":1}[s] if limit else len(pool)
            # Prefer distinct artists, rather than repeatedly sampling a single performer.
            for _ in range(min(cap,len(pool))):
                index=min(range(len(pool)),key=lambda i:usage.get((s,pool[i]["artist"]),0))
                r=pool.pop(index);usage[(s,r["artist"])]=usage.get((s,r["artist"]),0)+1
                selected.append(dict(r,split=s))
    return selected

def fetch_range(start,end,work,url=URL,archive_size=SIZE):
    size=end-start+1
    with TemporaryDirectory(dir=work) as temp:
        p=Path(temp)/"part"; h=Path(temp)/"headers"
        subprocess.run(["curl","-fsSL","--retry","2","--max-time","90","--max-filesize",str(size),
                        "-r",f"{start}-{end}","-D",str(h),url,"-o",str(p)],check=True)
        if f"content-range: bytes {start}-{end}/{archive_size}" not in h.read_text().lower() or p.stat().st_size!=size:
            raise ValueError("Invalid archive range response")
        return p.read_bytes()

class Archive:
    def __init__(self,path,work,workers=4,*,url=URL,archive_size=SIZE):
        self.remote=path is None;self.work=work;self.workers=workers;self.url=url;self.archive_size=archive_size
        if self.remote:
            self.path=Path(work)/"archive.zip"
            tail=fetch_range(archive_size-65536,archive_size-1,work,url,archive_size)
            off=tail.rfind(b"PK\x05\x06")
            if off<0:raise ValueError("ZIP directory not found")
            _,_,_,_,_,length,start,_=struct.unpack_from("<4s4H2LH",tail,off)
            if length>10_000_000 or start+length>archive_size:raise ValueError("Unexpected ZIP index")
            directory=fetch_range(start,archive_size-1,work,url,archive_size)
            with open(self.path,"wb") as f:f.seek(start);f.write(directory)
        else:self.path=Path(path)
        self.z=zipfile.ZipFile(self.path)
        infos=sorted(self.z.infolist(),key=lambda i:i.header_offset)
        self.ranges={a.filename:(a.header_offset,b.header_offset-1) for a,b in zip(infos,infos[1:])}
        self.loaded=set()
    def prefetch(self,names):
        if not self.remote:return
        missing=[n for n in dict.fromkeys(names) if n not in self.loaded]
        def load(name):
            a,b=self.ranges[name]
            if b-a>25_000_000:raise ValueError("Unexpectedly large member range")
            data=fetch_range(a,b,self.work,self.url,self.archive_size)
            with open(self.path,"r+b") as f:f.seek(a);f.write(data)
            return name
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for name in pool.map(load,missing):self.loaded.add(name)
        # Discard buffered reads of sparse holes adjacent to freshly fetched members.
        if missing:
            self.z.close()
            self.z=zipfile.ZipFile(self.path)
    def read(self,name):return self.z.read(name)

def import_hmd(out,archive=None,ragas=None,limit=None,seed=17,workers=4,reuse=None,allow_missing_validation=False,resume=False):
    out=Path(out)
    if out.exists() and not resume:raise ValueError("Output directory already exists")
    if resume and not (out/"manifest.json").is_file():raise ValueError("Resume requires an existing manifest")
    if limit is not None and limit<4:raise ValueError("Need at least four recordings per class")
    if not 1<=workers<=8:raise ValueError("workers must be 1–8")
    with TemporaryDirectory() as work:
        a=Archive(archive,work,workers)
        meta=BASE+"_info_/path_mbid_ragaid.json"; mapping=BASE+"_info_/ragaId_to_ragaName_mapping.json"
        a.prefetch([meta,mapping]); m=json.loads(a.read(meta)); labels=json.loads(a.read(mapping))
        # Archive filenames sanitize punctuation differently from metadata.
        stems={n.rsplit("_",1)[-1].removesuffix(".pitch"):n.removesuffix(".pitch")
               for n in a.z.namelist() if n.startswith(BASE+"features/") and n.endswith(".pitch")}
        choices=[]
        for x in m.values():
            name=labels[x["ragaid"]]; label=NAMES.get(name,name)
            if ragas and label not in ragas:continue
            stem=stems.get(x["mbid"])
            if stem is None:raise ValueError(f"Missing pitch member for {x['mbid']}")
            choices.append(dict(id=x["mbid"],raga=label,source_label=name,raga_id=x["ragaid"],artist=x["path"].split("/")[-3],stem=stem))
        if ragas and {r["raga"] for r in choices}!=set(ragas):raise ValueError("Unknown or absent HMD class")
        chosen=balanced_split(choices,seed,limit,allow_missing_validation)
        previous={}
        if reuse:
            reuse=Path(reuse);old=json.loads((reuse/"manifest.json").read_text())
            if old.get("doi")!=DOI or not old.get("complete"):raise ValueError("Reuse corpus must be complete and from the same source")
            previous={r["id"]:r for r in old["recordings"]}
        print(f"Selected {len(chosen)} recordings / {len(set(r['raga'] for r in chosen))} classes",flush=True)
        out.mkdir(parents=True,exist_ok=resume)
        rows=[]
        if resume:
            old=json.loads((out/"manifest.json").read_text())
            if old.get("complete") or old.get("doi")!=DOI or old.get("seed")!=seed:
                raise ValueError("Resume requires matching incomplete corpus")
            rows=old["recordings"]
            if [(r["id"],r["split"]) for r in rows]!=[(r["id"],r["split"]) for r in chosen[:len(rows)]]:
                raise ValueError("Resume selection changed; use a new directory")
            if any(not (out/r["file"]).is_file() for r in rows):raise ValueError("Resume data missing")
            print(f"Resuming {len(rows)}/{len(chosen)}",flush=True)
        def save_manifest(complete):
            temp=out/"manifest.tmp"
            temp.write_text(json.dumps(dict(source="CompMusic HMD",doi=DOI,license="CC BY 4.0",seed=seed,complete=complete,
                split_policy="artist-disjoint across all selected ragas; recording MBID identity",
                allow_missing_validation=allow_missing_validation,recordings=rows),indent=2))
            temp.replace(out/"manifest.json")
        # Small batches to bound memory/network and show progress.
        for i in range(len(rows),len(chosen),6):
            batch=chosen[i:i+6]
            a.prefetch([r["stem"]+ext for r in batch if r["id"] not in previous for ext in (".pitch",".tonicFine")])
            for r in batch:
                if r["id"] in previous:
                    import shutil
                    old=previous[r["id"]]
                    if old["raga"]!=r["raga"] or old["artist"]!=r["artist"]:raise ValueError("Reuse metadata mismatch")
                    file=r["id"]+".npz"
                    shutil.copyfile(reuse/old["file"],out/file)
                    rows.append(dict({k:v for k,v in r.items() if k!="stem"},file=file,sa_hz=old["sa_hz"],
                                    feature_sha256=old["feature_sha256"],tonic_sha256=old["tonic_sha256"]))
                    continue
                pitch=a.read(r["stem"]+".pitch"); tonic=a.read(r["stem"]+".tonicFine")
                from io import BytesIO
                data=np.loadtxt(BytesIO(pitch),ndmin=2)
                if data.shape[1]!=2 or len(data)<100 or not np.isfinite(data).all() or np.any(np.diff(data[:,0])<=0):
                    raise ValueError(f"Invalid pitch data {r['id']}")
                sa=float(tonic.strip())
                if not 50<=sa<=1000:raise ValueError("Invalid tonic")
                if not re.fullmatch(r"[a-zA-Z0-9-]+",r["id"]):raise ValueError("Invalid recording ID")
                file=r["id"]+".npz"
                np.savez_compressed(out/file,times=data[:,0],hz=np.where(data[:,1]>0,data[:,1],0).astype(np.float32))
                rows.append(dict({k:v for k,v in r.items() if k!="stem"},file=file,sa_hz=sa,
                            feature_sha256=hashlib.sha256(pitch).hexdigest(),tonic_sha256=hashlib.sha256(tonic).hexdigest()))
            save_manifest(False)
            print(f"Imported {len(rows)}/{len(chosen)}",flush=True)
        a.z.close()
        save_manifest(True)
    return out/"manifest.json"

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archive",type=Path)
    p.add_argument("--output",required=True,type=Path);p.add_argument("--ragas",nargs="+")
    p.add_argument("--all-ragas",action="store_true");p.add_argument("--resume",action="store_true");p.add_argument("--reuse",type=Path)
    p.add_argument("--allow-missing-validation",action="store_true");p.add_argument("--per-raga",type=int);p.add_argument("--seed",type=int,default=17);p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    if not args.archive and not args.ragas and not args.all_ragas:p.error("For selective remote import specify --ragas, or use local --archive")
    try:import_hmd(args.output,args.archive,args.ragas,args.per_raga,args.seed,args.workers,args.reuse,args.allow_missing_validation,args.resume)
    except (OSError,ValueError,subprocess.CalledProcessError,zipfile.BadZipFile,KeyError) as exc:p.error(str(exc))
