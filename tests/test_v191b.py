import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota.rhythm_corpus import inventory, stable_cycles, frame_targets, group_splits, check_split_isolation, annotations


class RhythmCorpusTests(unittest.TestCase):
    def test_conservative_targets_and_overlap(self):
        row=dict(culture="hindustani",sam_s=[1.,3.,5.,9.,11.],
                 tempo_segments=[dict(start_s=0.,end_s=12.,matras_per_cycle=8,sama_interval_s=2.)])
        self.assertEqual(stable_cycles(row),[(1.,3.),(3.,5.),(9.,11.)])
        times=np.arange(.02,12,.01)
        target,refs,cycles=frame_targets(times,row,12.)
        self.assertEqual(len(refs),5)
        self.assertEqual(int((target==1).sum()),5)
        self.assertEqual(target[np.argmin(abs(times-7))],-1)
        self.assertEqual(target[np.argmin(abs(times-2))],0)
        row["tempo_segments"].append(dict(start_s=2.9,end_s=3.1,matras_per_cycle=None,sama_interval_s=None))
        self.assertEqual(stable_cycles(row),[(9.,11.)])

    def test_groups_include_accompanists(self):
        rows=[]
        for culture in ("hindustani","carnatic"):
            for i in range(4):
                rows.append(dict(mbid=f"{culture}-{i}",culture=culture,eligible=True,performer_mbids=[culture+str(i//2) if i<2 else culture+str(i)],session_mbids=[culture+"session"+str(i)]))
        group_splits(rows);check_split_isolation(rows)
        self.assertEqual(rows[0]["split"],rows[1]["split"])
        for culture in ("hindustani","carnatic"):
            self.assertEqual({r["split"] for r in rows if r["culture"]==culture},{"train","validation","development_test"})
        rows[1]["split"]="validation" if rows[0]["split"]!="validation" else "train"
        with self.assertRaisesRegex(ValueError,"leakage"):check_split_isolation(rows)

    def test_carnatic_alternate_filename_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);d=root/"saraga1.5_carnatic";folder=d/"release"/"song";folder.mkdir(parents=True)
            mid="11111111-1111-1111-1111-111111111111";artist="22222222-2222-2222-2222-222222222222";session="33333333-3333-3333-3333-333333333333"
            p=folder/"Other prefix.json";p.write_text(json.dumps(dict(mbid=mid,length=10000,artists=[{"artist":{"mbid":artist}}],concert=[{"mbid":session}],taala=[{"common_name":"Adi"}])))
            for ext,content in [(".mp3",b"fixture"),(".sama-manual.txt",b"1\n3\n5\n"),(".tempo-manual.txt",b"240,120,2,8,2")]:
                p.with_suffix(ext).write_bytes(content)
            with (d/"file_paths.csv").open("w") as f:
                wr=csv.DictWriter(f,fieldnames=["mbid","filepath"]);wr.writeheader();wr.writerow({"mbid":mid,"filepath":"release/song/song"})
            rows=inventory(root)["recordings"]
            self.assertEqual(len(rows),1)
            self.assertTrue(rows[0]["eligible"])
            self.assertEqual(rows[0]["carnatic_tempo"]["published_beats_per_cycle"],8)
            self.assertEqual(rows[0]["recording_taal_labels"],["Adi"])
            self.assertTrue(rows[0]["audio_file"].endswith("Other prefix.mp3"))
            self.assertEqual(rows[0]["stable_cycle_pairs"],2)
            p.with_suffix(".sama-manual.txt").write_text("-1\n")
            self.assertEqual(annotations(p,"carnatic")[0],[])
