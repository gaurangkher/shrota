import argparse
import json
import sys
from time import monotonic
from pathlib import Path

from . import analyze


def main():
    parser = argparse.ArgumentParser(description="Analyze local audio and emit JSON")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--sa", type=float, help="Known Sa frequency in Hz")
    parser.add_argument("-o", "--output", type=Path, help="New JSON file (default stdout)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--separation", choices=["hpss","demucs","mix"], default="hpss")
    group.add_argument("--stems", type=Path, help="Directory with vocals.wav and drums.wav")
    parser.add_argument("--tracker", choices=["auto","periodic","neural","crepe"], default="auto")
    parser.add_argument("--crepe-model", choices=["full", "tiny"], default="full",
                        help="CREPE capacity: full (default) or faster tiny model")
    parser.add_argument("--quiet", action="store_true", help="Suppress Shrota stage and pitch progress")
    parser.add_argument("--window", type=int, default=30, help="Analysis window in seconds")
    parser.add_argument("--contour", action="store_true", help="Include frame-level Hz")
    parser.add_argument("--reassess", action="store_true", help="Interpret a saved JSON contour instead of audio; preserve its time windows")
    parser.add_argument("--harmony-audio", type=Path, help="Optional matching audio file for harmony during --reassess")
    parser.add_argument("--cache-dir", type=Path, help="Reuse per-recording extraction measurements from this directory")
    parser.add_argument("--refresh-cache", action="store_true", help="Force extraction even if a cache entry exists")
    parser.add_argument("--references", type=Path, help="Independent phrase, singer and tabla reference manifest")
    parser.add_argument("--vocal-stem", type=Path, help="Aligned isolated vocals for --reassess")
    parser.add_argument("--drum-stem", type=Path, help="Aligned isolated drums for --reassess")
    parser.add_argument("--raga-model", type=Path, help="Optional learned melodic sequence model")
    parser.add_argument("--raga-joint-model", type=Path, help="Optional learned model that ranks Sa and raga together")
    parser.add_argument("--phrase-model", type=Path, help="Optional local research-only learned Saraga phrase model")
    parser.add_argument("--phrase-pipeline", type=Path, help="Optional local Saraga V17.1–3 phrase pipeline")
    parser.add_argument("--rhythm-v191a", action="store_true", help="Joint pulse hierarchy, tempo and recurrence analysis")
    parser.add_argument("--profile", choices=["acoustic","research-full","research-rhythm-v195"], help="Reusable analysis profile; V19.5 requires a local research bundle")
    parser.add_argument("--musicology",action="store_true",help="Add V19.7 raga evidence, V20 events and V21 graph; opt-in hypotheses only")
    parser.add_argument("--storytelling",action="store_true",help="Add V22-V24 evidence-grounded interpretation layers")
    parser.add_argument("--lyric-sidecar",type=Path,help="Exact-recording user-provided lyric timing sidecar")
    parser.add_argument("--knowledge-cards",type=Path,help="Authorized local musicology reference summaries")
    parser.add_argument("--rhythm-v195-bundle",type=Path,help="Local research-only phase bundle")
    parser.add_argument("--allow-research-only",action="store_true",help="Authorize opt-in local V19.5 research inference")
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="Directory for research-full model files")
    parser.add_argument("--percussion-v19", action="store_true", help="Measure continuous 6-band percussion and exploratory cycles (V19.1)")
    parser.add_argument("--advanced", action="store_true", help="Enable V17.4–V18.1 framework, tonic, open-raga and rhythmic evidence")
    parser.add_argument("--framework", choices=["auto","indian_classical","harmonic","fusion"], default="auto")
    parser.add_argument("--open-raga-model", type=Path, help="Optional HMD open-raga prototype and selection gate")
    parser.add_argument("--rhythm-model", type=Path, help="Optional research-only Saraga pitch rhythm model")
    parser.add_argument("--raga-catalog", type=Path, help="Extend built-in catalogue from sourced JSON profiles")
    parser.add_argument("--tonic-strategy", choices=["joint","melody"],default="joint",help="Joint multi-source Sa estimation (default), or legacy vocal-only")
    parser.add_argument("--reestimate-sa", action="store_true",help="Ignore inherited manual Sa during reassessment")
    parser.add_argument("--tonic-ranker", type=Path, help="Optional supervised Sa ranker")
    parser.add_argument("--temporal",action="store_true",help="Overlapping temporal raga hypotheses")
    parser.add_argument("--temporal-window",type=int,default=20)
    parser.add_argument("--temporal-hop",type=int,default=10)
    args = parser.parse_args()
    started = monotonic()
    def progress(message):
        if not args.quiet:
            print(message, file=sys.stderr, flush=True)
    try:
        from .analysis_profiles import configure, verify_models
        if args.storytelling or args.lyric_sidecar or args.knowledge_cards:args.musicology=True
        profile = configure(args)
        if args.raga_catalog:
            from .raga_catalog import extend_catalog
            extend_catalog(args.raga_catalog)
        if args.output and args.output.exists():
            raise ValueError(f"Output file already exists: {args.output}")
        if (args.vocal_stem or args.drum_stem) and not args.reassess:
            raise ValueError("Use --stems for fresh extraction; individual stems are for --reassess")
        if args.harmony_audio and not args.reassess:
            raise ValueError("--harmony-audio is only for --reassess")
        if args.refresh_cache and not args.cache_dir:
            raise ValueError("--refresh-cache requires --cache-dir")
        if args.reassess and args.cache_dir:
            raise ValueError("--reassess and --cache-dir are alternative workflows")
        if args.reestimate_sa and (not args.reassess or args.sa is not None):
            raise ValueError("--reestimate-sa requires --reassess without --sa")
        if args.reassess:
            from .reanalysis import reassess_report
            progress("Reassessing stored contour; skipping source separation and pitch tracking")
            report = reassess_report(args.audio, args.sa, args.harmony_audio,vocal_stem=args.vocal_stem,drum_stem=args.drum_stem,inherit_manual_sa=not args.reestimate_sa,tonic_strategy=args.tonic_strategy,tonic_model=args.raga_model,tonic_ranker=args.tonic_ranker,percussion_v19=args.percussion_v19)
        elif args.cache_dir:
            from .cache import analyze_cached
            report = analyze_cached(args.audio,args.sa,cache_dir=args.cache_dir,
                                    separation=args.separation,stem_dir=args.stems,
                                    tracker=args.tracker,window_s=args.window,
                                    crepe_model=args.crepe_model,refresh=args.refresh_cache,
                                    progress=progress,tonic_strategy=args.tonic_strategy,tonic_model=args.raga_model,tonic_ranker=args.tonic_ranker,percussion_v19=args.percussion_v19)
        else:
            report = analyze(args.audio, args.sa, separation=args.separation,
                                  stem_dir=args.stems, tracker=args.tracker,
                                  window_s=args.window, contour=args.contour or bool(args.references) or bool(args.raga_model) or bool(args.raga_joint_model) or bool(args.phrase_model) or bool(args.phrase_pipeline) or args.advanced or bool(args.open_raga_model) or bool(args.rhythm_model) or args.framework!="auto" or args.temporal,
                                  crepe_model=args.crepe_model, progress=progress,tonic_strategy=args.tonic_strategy,tonic_model=args.raga_model,tonic_ranker=args.tonic_ranker,percussion_v19=args.percussion_v19)
        if args.references:
            from .references import apply_references
            progress("Matching independent P1 references")
            apply_references(report,args.references)
        if args.raga_model:
            from .raga_model import apply_model
            progress("Applying learned raga sequence model")
            apply_model(report,args.raga_model)
        if args.raga_joint_model:
            from .raga_joint import apply_model as apply_raga_joint
            progress("Ranking Sa and raga together")
            apply_raga_joint(report,args.raga_joint_model)
        if args.phrase_model:
            from .phrase_model import apply_model as apply_phrase_model
            progress("Applying learned melodic phrase model")
            apply_phrase_model(report, args.phrase_model)
        if args.phrase_pipeline:
            from .phrase_pipeline import apply_model as apply_phrase_pipeline
            progress("Applying learned phrase boundary, swara and raga context pipeline")
            apply_phrase_pipeline(report,args.phrase_pipeline)
        if args.temporal:
            from .temporal import attach_temporal
            attach_temporal(report,args.raga_model,args.temporal_window,args.temporal_hop)
        if args.advanced or args.open_raga_model or args.rhythm_model or args.framework!="auto":
            from .advanced import apply as apply_advanced
            progress("Applying advanced musical framework and rhythmic interpretation")
            apply_advanced(report, framework_mode=args.framework, open_raga_model=args.open_raga_model, rhythm_model=args.rhythm_model)
        if args.rhythm_v191a:
            from .rhythm_joint import apply as apply_joint
            progress("V19.1a: reconciling local pulse, recurrence and parallel rhythmic evidence")
            apply_joint(report,rhythm_model=args.rhythm_model)
        if args.rhythm_v195_bundle:
            from .rhythm_v195 import apply as apply_v195
            progress("V19.5: adding parallel research-only phase and tempo evidence")
            apply_v195(report,args.rhythm_v195_bundle,allow_research_only=args.allow_research_only)
        if args.rhythm_v191a or args.profile:
            verify_models(args,profile)
            profile["actual_extraction"] = {k:report.get("analysis_quality",{}).get(k) for k in ("separation","pitch_tracker","crepe_model","isolated_stems")}
            report["analysis_profile"] = profile
        if args.musicology:
            from .musicology import apply as apply_musicology
            progress("V19.7/V20/V21: assembling raga evidence, event timeline and evidence graph")
            apply_musicology(report,storytelling=args.storytelling,lyrics=args.lyric_sidecar,knowledge=args.knowledge_cards)
        data = json.dumps(report, indent=2, allow_nan=False)
        progress("Writing JSON report")
        if args.output:
            with args.output.open("x", encoding="utf8") as file:
                print(data, file=file)
        else:
            print(data)
        progress(f"Analysis complete in {monotonic()-started:.1f}s")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
