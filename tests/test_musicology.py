import copy
import json
import unittest

from shrota import musicology


class MusicologyTests(unittest.TestCase):
    def test_empty_report_abstains_and_preserves(self):
        r={"duration_s":10.,"source_sha256":"a"*64,"melody":{},"rhythm":{}}
        old=copy.deepcopy(r)
        self.assertIs(musicology.apply(r),r)
        self.assertEqual({k:r[k] for k in old},old)
        self.assertFalse(r["raga_intelligence_v197"]["raga_confirmed"])
        self.assertEqual(r["musical_events_v20"]["events"],[])
        self.assertEqual(r["musical_evidence_graph_v21"]["edges"],[])
        before=json.dumps(r,sort_keys=True,allow_nan=False)
        musicology.apply(r)
        self.assertEqual(before,json.dumps(r,sort_keys=True,allow_nan=False))
