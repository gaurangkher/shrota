"""Answer the Paper 1 pilot questions from whole recordings instead of 60 s excerpts.

The questions and accepted answers come from an existing pilot run. Raga uses the
full pitch contour. Matras per cycle uses every 60 s window centred in the
annotated section that holds the pilot excerpt. The section limits are used to
select windows and are not given to the model.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from shrota import cycle_count, raga_joint


def score(run, pitch, drums, raga_model, count_model):
    sources = {r["id"]: r for r in json.loads((run/"private/sources.json").read_text())}
    questions = [json.loads(line) for line in (run/"private/manifest.jsonl").read_text().splitlines()]
    contours = {r["mbid"]: r for r in json.loads((pitch/"manifest.json").read_text())["recordings"]}
    onsets = {r["mbid"]: r for r in json.loads((drums/"manifest.json").read_text())["recordings"]}
    ragas, counts = raga_joint.load(raga_model), cycle_count.load(count_model)
    answers, sections = [], []
    for q in questions:
        source = sources[q["id"]]
        mbid = source["mbid"]
        if (f"saraga:{mbid}" in ragas[0]["training_ids"] or mbid in ragas[0]["training_ids"]
                or mbid in counts["meta"]["training_ids"]):
            raise ValueError("Pilot recording was used for training")
        with np.load(pitch/contours[mbid]["file"], allow_pickle=False) as z:
            found = raga_joint.rank(z["times"], z["hz"], ragas)
        with np.load(drums/onsets[mbid]["feature_file"], allow_pickle=False) as z:
            windows = cycle_count.timeline(z["onset_flux"], counts)
        middle, given = (source["start_s"]+source["end_s"])/2, {"raga": found["raga"] if found else None}
        for s in onsets[mbid]["tempo_segments"]:
            if s["matras_per_cycle"]:
                count = cycle_count.pool(windows, s["start_s"], s["end_s"])
                sections.append(dict(id=q["id"], start_s=s["start_s"], actual=int(s["matras_per_cycle"]), predicted=count))
                if s["start_s"] <= middle <= s["end_s"]:
                    given.update(count=str(count) if count else None, taal=cycle_count.CONVENTIONAL.get(count))
        for item in q["questions"]:
            answer = given.get(item["id"])
            accepted = [a.casefold() for a in item["accepted_answers"]]
            answers.append(dict(id=q["id"], question=item["id"], answer=answer, accepted=item["accepted_answers"],
                                correct=answer is not None and answer.casefold() in accepted))
    kinds = sorted({a["question"] for a in answers})
    return dict(correct=sum(a["correct"] for a in answers), questions=len(answers),
                by_kind={k: f"{sum(a['correct'] for a in answers if a['question'] == k)}/{sum(a['question'] == k for a in answers)}"
                         for k in kinds},
                sections_correct=sum(s["actual"] == s["predicted"] for s in sections), sections=len(sections),
                answers=answers, section_details=sections)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Pilot run folder, e.g. artifacts/paper1-dev-v1")
    p.add_argument("--pitch", type=Path, default=Path("datasets/saraga-v16-full/corpus"))
    p.add_argument("--drums", type=Path, default=Path("datasets/saraga-rhythm-hindustani-full"))
    p.add_argument("--raga-model", type=Path, required=True)
    p.add_argument("--count-model", type=Path, required=True)
    p.add_argument("-o", "--output", type=Path, required=True)
    a = p.parse_args()
    result = score(a.run, a.pitch, a.drums, a.raga_model, a.count_model)
    with a.output.open("x") as f:
        json.dump(result, f, indent=1)
    print({k: v for k, v in result.items() if k not in ("answers", "section_details")})


if __name__ == "__main__":
    main()
