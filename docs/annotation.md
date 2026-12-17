# ShrotaAnnotator

The annotation application is a local-only listening and review workflow. It has no multiuser authentication or external hosting support. Do not expose the listening server to the internet.

1. Copy `benchmarks/song-review.example.json` to `benchmarks/song-review.json` (do not overwrite an existing local queue).
2. Place a recording you may use for research in a local audio directory; name its stem after the queue ID, e.g. `example-recording.mp3`.
3. Generate the report from the same exact file with `shrota /path/to/example-recording.mp3 --contour --temporal -o artifacts/example-recording.json`.
4. Set its queue entry's `report` field to `../artifacts/example-recording.json`. The source hash in that report must match the audio file before review is possible.
5. Launch:

```bash
shrota-annotator benchmarks/song-review.json \
  --audio-dir /path/to/audio --reviews benchmarks/independent-reviews
```

Visit `http://127.0.0.1:8765`. A reviewer who has not seen the predictions can record Sa, alternative raga names, nonoverlapping labeled intervals, a review method and uncertainty. The UI hides ML predictions and documentary labels. A notes-only abstention is valid but cannot become a gold label. Submitted reviews are stored separately and cannot be silently overwritten.

A curator checks identity, review independence, and disagreements before selecting a review. Example `benchmarks/selected-reviews.json` (fill in real reviewer ID and evidence):

```json
{"example-recording": {"reviewer": "musician_01", "rationale": "Independent review and recording identity verified"}}
```

```bash
shrota-annotator benchmarks/song-review.json \
  --audio-dir /path/to/audio --reviews benchmarks/independent-reviews \
  --selection benchmarks/selected-reviews.json --export benchmarks/song-review-reviewed.json
python -m shrota.song_benchmark benchmarks/song-review-reviewed.json \
  -o benchmarks/song-review-evaluation.json
```

Keep original reviews and manifests; they are intentionally excluded from Git. Obtain contributors' permission before sharing their annotations; store reviewer IDs rather than unnecessary personal information. Do not export a review as gold if its independence, identity or musical evidence is unverified. Do not reuse held-out song gold for training.
