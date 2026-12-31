"""Explicit reusable CLI analysis profiles; fail closed on missing model files."""
from pathlib import Path
from .provenance import sha256_file

MODELS = {
    "tonic_ranker":"tonic-hmd-v16.json", "raga_model":"raga-hmd-v16.json",
    "phrase_model":"phrase-saraga-v17.json", "phrase_pipeline":"phrase-pipeline-v173.json",
    "open_raga_model":"raga-open-v176.json", "rhythm_model":"rhythm-saraga-v18.json",
}
PROFILES = ("acoustic", "research-full", "research-rhythm-v195")


def configure(args):
    if args.profile:
        args.rhythm_v191a=True
        if args.profile=="research-full":
            args.temporal=True
            for key,filename in MODELS.items():
                if getattr(args,key) is None:setattr(args,key,args.models_dir/filename)
    if getattr(args,"musicology",False):
        args.rhythm_v191a=True
        args.temporal=True
    bundle=getattr(args,"rhythm_v195_bundle",None)
    if args.profile=="research-rhythm-v195" and bundle is None:
        raise ValueError("research-rhythm-v195 requires --rhythm-v195-bundle")
    if bundle is not None:
        if not getattr(args,"allow_research_only",False):raise ValueError("V19.5 requires --allow-research-only")
        from .rhythm_v195 import verify_bundle
        verify_bundle(bundle)
        args.rhythm_v191a=True
    if args.rhythm_v191a:
        args.percussion_v19=True
        args.advanced=True
        args.contour=True
    # Resolve the complete set before doing expensive extraction.
    models={}
    for key in MODELS:
        path=getattr(args,key)
        if path is None:continue
        if not path.is_file():raise ValueError(f"Missing model --{key.replace('_','-')}: {path}")
        models[key]={"file":path.name,"sha256":sha256_file(path)}
    return dict(name=args.profile or "custom",models=models,model_count=len(models),
                rhythm_v195_bundle={"file":bundle.name,"sha256":sha256_file(bundle)} if bundle else None,
                research_only=bool(bundle) or any(k in models for k in ("phrase_model","phrase_pipeline","rhythm_model")),
                settings=dict(musicology=getattr(args,"musicology",False),rhythm_v191a=args.rhythm_v191a,percussion_v19=args.percussion_v19,
                              advanced=args.advanced,temporal=args.temporal,framework=args.framework,
                              tracker=args.tracker,tonic_strategy=args.tonic_strategy,
                              separation="stems" if args.stems else args.separation,
                              mode="reassess" if args.reassess else "audio"))


def verify_models(args,profile):
    if profile.get("rhythm_v195_bundle"):
        from .rhythm_v195 import verify_bundle
        if sha256_file(args.rhythm_v195_bundle)!=profile["rhythm_v195_bundle"]["sha256"]:
            raise ValueError("V19.5 bundle changed during analysis")
        verify_bundle(args.rhythm_v195_bundle)
    for key,model in profile["models"].items():
        if sha256_file(getattr(args,key))!=model["sha256"]:
            raise ValueError(f"Model changed during analysis: {key}")
