"""Run Demucs 4's CLI with a local WAV writer instead of TorchAudio.save.

Only the child process's Demucs WAV export is changed. Model inference,
normalization and separation remain under Demucs' control.
"""
from pathlib import Path


def save_wav(wav, path, samplerate, clip="rescale", bits_per_sample=16,
             as_float=False, **_kwargs):
    import soundfile as sf
    from demucs.audio import prevent_clip

    if Path(path).suffix.lower() != ".wav":
        raise ValueError("Shrota's Demucs adapter supports WAV output only")
    samples = prevent_clip(wav, mode=clip).detach().cpu().numpy().T
    subtype = "FLOAT" if as_float else f"PCM_{bits_per_sample}"
    sf.write(str(path), samples, samplerate, format="WAV", subtype=subtype)


def main():
    # Fail before expensive inference if the optional dependencies are missing.
    try:
        import soundfile  # noqa: F401
        from demucs import separate
    except ImportError as exc:
        raise SystemExit(f"Demucs adapter dependency unavailable: {exc}. "
                         "Install requirements-models.txt.") from exc

    # Demucs 4 imports its writer into this module. Replace only that binding,
    # in an isolated child process; do not modify installed package files.
    separate.save_audio = save_wav
    separate.main()


if __name__ == "__main__":
    main()
