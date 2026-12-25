"""Content-addressed, song-specific extraction evidence, shared interpretation."""
import hashlib
import json
import os
import tempfile
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

from . import analyze
from .reanalysis import reassess_report
from .provenance import sha256_file

# Bump when extraction/measurement semantics or model weights are changed.
EXTRACTION_VERSION = 2


def cache_identity(path, separation, stem_dir, tracker, crepe_model, window_s, percussion_v19=False):
    inputs = {"audio_sha256": sha256_file(path)}
    if stem_dir is not None:
        inputs["stems"] = {name: sha256_file(Path(stem_dir)/name)
                           for name in ("vocals.wav","drums.wav","bass.wav","other.wav")
                           if (Path(stem_dir)/name).is_file()}
    packages = {}
    for package in ((["torch", "torchaudio", "demucs"] if separation=="demucs" and stem_dir is None else [])+
                    (["torch", "torchcrepe"] if tracker=="crepe" else [])):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    if tracker in ("neural","auto"):
        inputs["ranker_sha256"] = sha256_file(Path(__file__).with_name("ranker.npz"))
    settings = dict(extraction_version=EXTRACTION_VERSION, packages=packages,
                    separation="stems" if stem_dir is not None else separation,
                    tracker=tracker, crepe_model=crepe_model if tracker=="crepe" else None,
                    window_s=window_s, inputs=inputs)
    if percussion_v19:settings["percussion_v19_version"]="19.1"
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return key, settings


def measurement_snapshot(report):
    """Keep reusable measurements; do not freeze raga/taal interpretation."""
    m = report["melody"]
    snapshot = dict(schema_version=report["schema_version"], file=report["file"],
                duration_s=report["duration_s"], source_sha256=report["source_sha256"],
                analysis_quality=report["analysis_quality"],
                melody={k:m[k] for k in ("contour","tonic_evidence") if k in m},
                rhythm=report["rhythm"], harmony=report.get("harmony"),
                percussion=report.get("percussion"),
                vocalists=report["vocalists"], tabla=report["tabla"],
                sections=[dict(start_s=s["start_s"],end_s=s["end_s"],rhythm=s["rhythm"])
                          for s in report.get("sections",[])], limitations=report.get("limitations",[]))
    if "percussion_v19" in report:snapshot["percussion_v19"]=report["percussion_v19"]
    return snapshot


def analyze_cached(path, sa_hz=None, *, cache_dir, separation="hpss", stem_dir=None,
                   tracker="auto", window_s=30, crepe_model="full", refresh=False,
                   progress=None, tonic_strategy="joint", tonic_model=None, tonic_ranker=None, percussion_v19=False):
    if sa_hz is not None and not 50 <= sa_hz <= 1000:
        raise ValueError("Sa must be between 50 and 1000 Hz")
    key, settings = cache_identity(path,separation,stem_dir,tracker,crepe_model,window_s,percussion_v19)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / (key+".json")
    if target.is_file() and not refresh:
        if progress:
            progress("Extraction cache hit; reinterpreting saved measurements")
        snapshot = json.loads(target.read_text())
        if snapshot.get("cache_identity") != settings:
            raise ValueError("Extraction cache identity mismatch; use --refresh-cache")
        report = reassess_report(target,sa_hz,inherit_manual_sa=False,tonic_strategy=tonic_strategy,tonic_model=tonic_model,tonic_ranker=tonic_ranker)
        report["file"] = Path(path).name
        hit = True
    else:
        if progress:
            progress("Extraction cache miss; running requested audio models")
        # Always extract with automatic Sa; manual overrides are interpretation only.
        report = analyze(path, separation=separation,stem_dir=stem_dir,
                         tracker=tracker,window_s=window_s,crepe_model=crepe_model,
                         contour=True,progress=progress,percussion_v19=percussion_v19,tonic_strategy=tonic_strategy,tonic_model=tonic_model,tonic_ranker=tonic_ranker)
        report["source_sha256"] = settings["inputs"]["audio_sha256"]
        if cache_identity(path,separation,stem_dir,tracker,crepe_model,window_s,percussion_v19)[0] != key:
            raise ValueError("Audio or stems changed during extraction; cache not written")
        snapshot = measurement_snapshot(report)
        snapshot["cache_identity"] = settings
        # Write atomically; concurrent readers never observe a partial JSON file.
        name = None
        try:
            with tempfile.NamedTemporaryFile(mode="w",dir=cache_dir,delete=False,encoding="utf-8") as f:
                name=f.name
                json.dump(snapshot,f,allow_nan=False,separators=(",",":"))
            os.replace(name,target)
        finally:
            if name and os.path.exists(name):
                os.unlink(name)
        if sa_hz is not None:
            report = reassess_report(target,sa_hz,inherit_manual_sa=False,tonic_strategy=tonic_strategy,tonic_model=tonic_model,tonic_ranker=tonic_ranker)
        report["file"] = Path(path).name
        hit = False
    report.pop("cache_identity",None)
    report["extraction_cache"] = dict(hit=hit,key=key,version=EXTRACTION_VERSION,
                                      recording_sha256=settings["inputs"]["audio_sha256"])
    return report
