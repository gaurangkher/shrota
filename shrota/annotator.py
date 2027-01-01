"""ShrotaAnnotator: local blind review and explicit benchmark export."""
import argparse
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import secrets
from urllib.parse import urlparse

ID = re.compile(r'[A-Za-z0-9_-]{1,100}\Z')
AUDIO_EXT = {'.mp3','.wav','.m4a','.ogg','.flac','.aac','.opus','.webm'}
WEB = Path(__file__).with_name('annotator_web')


def sha(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def number(x):
    return type(x) in (float,int) and math.isfinite(x)


def labels(x):
    if not isinstance(x,list) or not all(isinstance(v,str) and v.strip() and len(v)<=100 for v in x):
        raise ValueError('Expected a list of nonempty raga names')
    return list(dict.fromkeys(v.strip() for v in x))


def validate_annotation(ann,duration):
    if not isinstance(ann,dict):raise ValueError('Annotation is required')
    if not number(duration) or duration<=0:raise ValueError('Invalid recording duration')
    clean={}; ragas=labels(ann.get('ragas',[]))
    if ragas:clean['ragas']=ragas
    if ann.get('sa_hz') is not None:
        x=ann['sa_hz']
        if not number(x) or not 50<=x<=1000:raise ValueError('Sa must be 50–1000 Hz')
        clean['sa_hz']=x
    raw=ann.get('segments',[])
    if not isinstance(raw,list):raise ValueError('Segments must be a list')
    segments=[];last=0
    for s in raw:
        a,b=s.get('start_s'),s.get('end_s');r=labels(s.get('ragas',[]))
        if not number(a) or not number(b) or not last<=a<b<=duration or not r:
            raise ValueError('Segments must be ordered, nonoverlapping, labeled and within duration')
        segments.append(dict(start_s=a,end_s=b,ragas=r));last=b
    if segments:clean['segments']=segments
    # Lazy import preserves the original schema while enabling P0 labels.
    from .benchmark_p0 import validate_extended
    clean.update(validate_extended(ann,duration))
    return clean


class ReviewStore:
    def __init__(self,manifest,audio_dir,reviews):
        self.manifest=Path(manifest).resolve(); self.audio_dir=Path(audio_dir).resolve(); self.reviews=Path(reviews).resolve()
        self.reviews.mkdir(parents=True,exist_ok=True)
        data=read(self.manifest)
        if data.get('version')!=1:raise ValueError('Unknown song manifest schema')
        self.songs={}
        for e in data['songs']:
            k=e['id']
            if not ID.fullmatch(k) or k in self.songs:raise ValueError('Invalid song identity')
            self.songs[k]=e

    def recording(self,k):
        e=self.songs[k]
        candidates=[p for p in self.audio_dir.iterdir() if p.stem.casefold()==k.casefold() and p.suffix.lower() in AUDIO_EXT and p.is_file() and p.resolve().is_relative_to(self.audio_dir)]
        if e.get('audio_file'):
            file=(self.audio_dir/e['audio_file']).resolve()
            if not file.is_relative_to(self.audio_dir) or file.suffix.lower() not in AUDIO_EXT or not file.is_file():
                raise ValueError('Invalid or missing local audio_file')
            candidates=[file]
        if len(candidates)!=1:raise ValueError('Provide exactly one local audio file named '+k+' with its audio extension')
        if not e.get('report'):raise ValueError('Generate and attach a Shrota analysis report before review')
        report=read(self.manifest.parent/e['report'])
        digest=sha(candidates[0]); duration=report.get('duration_s')
        if not digest==report.get('source_sha256') or (e.get('recording_sha256') and digest!=e['recording_sha256']):
            raise ValueError('Audio and report SHA-256 do not match; regenerate report from this rendition')
        if not number(duration) or duration<=0:raise ValueError('Invalid duration')
        return candidates[0],digest,duration

    def queue(self):
        out=[]
        for k,e in self.songs.items():
            row=dict(id=k,title=e['title'],domain=e['domain'],ready=False)
            if e.get('status')=='reviewed':continue
            try:
                _,digest,duration=self.recording(k);row.update(ready=True,duration_s=duration,recording_sha256=digest)
            except (ValueError,OSError,KeyError) as ex:row['reason']=str(ex)
            out.append(row)
        return out

    def submit(self,data):
        k=data['id'];reviewer=data.get('reviewer','').strip();method=data.get('review_method','').strip()
        if not ID.fullmatch(reviewer) or not method or len(method)>2000:raise ValueError('Supply reviewer ID and review method')
        if data.get('blind') is not True:raise ValueError('Reviewer must attest independent blind listening')
        if self.songs[k].get('status')=='reviewed':raise ValueError('Song is already marked reviewed')
        _,digest,duration=self.recording(k)
        if data.get('recording_sha256')!=digest:raise ValueError('Recording changed; reload before review')
        annotation=validate_annotation(data.get('annotation'),duration)
        notes=data.get('notes','')
        if not isinstance(notes,str) or len(notes)>8000:raise ValueError('Invalid notes')
        if not annotation and not notes.strip():raise ValueError('Provide labels or explain an abstention')
        item=dict(version=1,id=k,reviewer=reviewer,review_method=method,blind=True,recording_sha256=digest,
                  timestamp=datetime.now(timezone.utc).isoformat(),annotation=annotation,notes=notes)
        path=self.reviews/(k+'--'+reviewer+'.json')
        with path.open('x') as f:json.dump(item,f,indent=2,allow_nan=False)
        return path.name

    def export(self,selection,out):
        """Explicit curator selection; unreconciled or abstaining labels never become gold."""
        data=read(self.manifest);out=Path(out).resolve()
        if data.get('benchmark_protocol')=='p0':
            raise ValueError('Use shrota.benchmark_p0 export for two-reviewer consensus')
        if not isinstance(selection,dict) or not selection:raise ValueError('Select at least one review explicitly')
        if set(selection)-self.songs.keys():raise ValueError('Unknown song in selection')
        for e in data['songs']:
            k=e['id']
            if k in selection:
                if e.get('status')=='reviewed':raise ValueError('Cannot replace existing reviewed entry')
                choice=selection[k]
                if not isinstance(choice,dict):raise ValueError('Select reviewer and curator rationale')
                reviewer=choice.get('reviewer',''); rationale=choice.get('rationale','')
                if not ID.fullmatch(reviewer) or not isinstance(rationale,str) or not rationale.strip():raise ValueError('Explicit reviewer and curator rationale required')
                item=read(self.reviews/(k+'--'+reviewer+'.json'));_,digest,duration=self.recording(k)
                if item.get('id')!=k or item.get('reviewer')!=reviewer or item.get('blind') is not True or item.get('recording_sha256')!=digest or not item.get('review_method'):
                    raise ValueError('Invalid or stale review')
                ann=validate_annotation(item['annotation'],duration)
                if not ann:raise ValueError('Abstention cannot be exported as gold')
                e.update(status='reviewed',reviewer=reviewer,review_method=item['review_method'],recording_sha256=digest,
                         annotation=ann,curator_rationale=rationale,review_timestamp=item['timestamp'])
            if e.get('report'):
                e['report']=os.path.relpath((self.manifest.parent/e['report']).resolve(),out.parent)
        with out.open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
        return out


def serve(store,port):
    token=secrets.token_urlsafe(24)
    class Handler(BaseHTTPRequestHandler):
        def allowed(self):return self.headers.get('Host') in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}')
        def send_bytes(self,body,kind,code=200):
            self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def js(self,obj,code=200):self.send_bytes(json.dumps(obj,allow_nan=False).encode(),'application/json',code)
        def do_GET(self):
            if not self.allowed():return self.send_error(403)
            route=urlparse(self.path).path
            try:
                if route=='/':return self.send_bytes((WEB/'index.html').read_bytes(),'text/html; charset=utf-8')
                if route=='/app.js':return self.send_bytes((WEB/'app.js').read_bytes(),'text/javascript; charset=utf-8')
                if route=='/api/queue':return self.js(dict(songs=store.queue(),token=token))
                if route.startswith('/audio/'):
                    p,_,_=store.recording(route.removeprefix('/audio/')); size=p.stat().st_size
                    a,b=0,size-1
                    match=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
                    if match:
                        a=int(match[1]);b=min(b,int(match[2])) if match[2] else b
                        if not 0<=a<=b:return self.send_error(416)
                    self.send_response(206 if match else 200);self.send_header('Content-Type',mimetypes.guess_type(p.name)[0] or 'application/octet-stream')
                    self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(b-a+1))
                    if match:self.send_header('Content-Range',f'bytes {a}-{b}/{size}')
                    self.end_headers()
                    with p.open('rb') as f:
                        f.seek(a);remaining=b-a+1
                        while remaining:
                            chunk=f.read(min(65536,remaining));
                            if not chunk:break
                            self.wfile.write(chunk);remaining-=len(chunk)
                    return
                self.send_error(404)
            except (ValueError,OSError,KeyError) as ex:self.js({'error':str(ex)},400)
        def do_POST(self):
            if not self.allowed() or self.headers.get('X-Review-Token')!=token:return self.send_error(403)
            if self.path!='/api/reviews':return self.send_error(404)
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=65536:raise ValueError('Invalid request size')
                self.js({'saved':store.submit(json.loads(self.rfile.read(n)))},201)
            except (ValueError,OSError,KeyError,TypeError,AttributeError) as ex:self.js({'error':str(ex)},400)
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'ShrotaAnnotator: http://127.0.0.1:{server.server_port}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('--audio-dir',required=True,type=Path);p.add_argument('--reviews',required=True,type=Path)
    p.add_argument('--port',type=int,default=8765);p.add_argument('--selection',type=Path);p.add_argument('--export',type=Path)
    a=p.parse_args()
    try:
        store=ReviewStore(a.manifest,a.audio_dir,a.reviews)
        if a.export or a.selection:
            if not a.export or not a.selection:p.error('--selection and --export are required together')
            print(store.export(read(a.selection),a.export))
        else:serve(store,a.port)
    except (ValueError,OSError,KeyError) as ex:p.error(str(ex))

if __name__=='__main__':main()
