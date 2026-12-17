"""Compare two local reports without distributing the source recording."""
import json
from pathlib import Path
import sys


def summary(data):
    notes = data["melody"]["notes"]
    valid = [n for n in notes if 69 <= n["median_hz"] <= 1100]
    seconds = sum(n["end_s"]-n["start_s"] for n in valid)
    return dict(out_of_range=len(notes)-len(valid), stable_seconds=round(seconds,2),
                stable_percent=round(100*seconds/data["duration_s"],2),
                bpm=data["rhythm"]["bpm"], sections=len(data.get("sections", [])))


if __name__ == "__main__":
    before, after = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    if any(before[k] != after[k] for k in ("duration_s", "file")):
        raise SystemExit("Expected the same file name and duration")
    print(json.dumps(dict(before=summary(before), after=summary(after)), indent=2))
    if summary(after)["out_of_range"] or not after.get("sections"):
        raise SystemExit("Invalid pitch or missing windows")
