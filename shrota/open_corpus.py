"""Import openly licensed raga recordings as extra training features.

Reads a CSV index of local audio files, extracts pitch with CREPE and writes a
manifest for `raga_joint train --extra`. The audio is never copied or stored.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .provenance import sha256_file

COLUMNS = ("id", "raga", "artist", "files", "sa_hz", "sa_source", "license", "source_url")
OPEN_LICENSES = ("CC0", "CC BY 3.0", "CC BY 4.0", "CC BY-SA 3.0", "CC BY-SA 4.0", "CC BY-NC-SA 4.0")
GAP = 1.  # seconds of silence between movements of one performance


def read_index(path):
    """Rows of the CSV index. Several files of one performance are joined with |."""
    with Path(path).open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(COLUMNS)-set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Index lacks columns: {', '.join(sorted(missing))}")
        rows = [{k: (r[k] or "").strip() for k in COLUMNS} for r in reader]
    seen = set()
    for r in rows:
        empty = [k for k in COLUMNS if not r[k]]
        if empty:
            raise ValueError(f"{r['id'] or 'row'}: empty {', '.join(empty)}")
        if not r["id"].replace("-", "").isalnum() or r["id"] in seen:
            raise ValueError(f"Invalid or duplicate id: {r['id']}")
        if r["license"] not in OPEN_LICENSES:
            raise ValueError(f"{r['id']}: licence {r['license']!r} is not in the open list")
        r["sa_hz"] = float(r["sa_hz"])
        if not 50 <= r["sa_hz"] <= 1000:
            raise ValueError(f"{r['id']}: invalid Sa")
        seen.add(r["id"])
    if not rows:
        raise ValueError("Empty index")
    return rows


def crepe_pitch(path):
    from .audio import decode
    from .pretrained import crepe_track
    return np.nan_to_num(np.asarray(crepe_track(decode(str(path)), model="tiny"), dtype=float))


def build(index, audio, output, extract=crepe_pitch):
    """Write pitch features and a manifest. `extract` returns Hz on a 10 ms clock."""
    rows, audio, output = read_index(index), Path(audio), Path(output)
    if output.exists():
        raise ValueError("Output directory already exists")
    files = {r["id"]: [audio/name.strip() for name in r["files"].split("|")] for r in rows}
    absent = [str(p) for paths in files.values() for p in paths if not p.is_file()]
    if absent:
        raise ValueError(f"Missing audio: {', '.join(absent)}")
    output.mkdir(parents=True)
    records = []
    for r in rows:
        times, hz, offset = [], [], 0.
        for path in files[r["id"]]:
            pitch = np.asarray(extract(path), dtype=np.float32)
            times.append(offset+.04+np.arange(len(pitch))*.01)
            hz.append(pitch)
            offset = times[-1][-1]+GAP
        times, hz = np.concatenate(times), np.concatenate(hz)
        np.savez_compressed(output/f"{r['id']}.npz", times=times, hz=hz)
        records.append(dict(id=r["id"], raga=r["raga"], artist=r["artist"], split="train", file=f"{r['id']}.npz",
                            sa_hz=r["sa_hz"], sa_source=r["sa_source"], license=r["license"], source_url=r["source_url"],
                            pitch_tracker="crepe-tiny", feature_sha256=hashlib.sha256(hz.tobytes()).hexdigest(),
                            audio_sha256=[sha256_file(p) for p in files[r["id"]]]))
        print(f"{len(records)}/{len(rows)}: {r['id']}", flush=True)
    manifest = output/"manifest.json"
    manifest.write_text(json.dumps(dict(source="Openly licensed recordings; see each record", complete=True,
                                        recordings=records), indent=2))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path, help="CSV with "+", ".join(COLUMNS))
    p.add_argument("--audio", type=Path, required=True, help="Folder holding the audio files")
    p.add_argument("-o", "--output", type=Path, required=True, help="New feature folder")
    a = p.parse_args()
    try:
        print(build(a.index, a.audio, a.output))
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
