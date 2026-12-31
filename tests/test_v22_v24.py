import json
import tempfile
import unittest
from pathlib import Path
from shrota import lyric_alignment as lyric, music_knowledge as knowledge, music_reasoning as reasoning, musicology
from shrota.musical_evidence_graph import pointer

SHA = 'a'*64

def fixture():
    return dict(duration_s=10., source_sha256=SHA, rhythm={},
                melody={'ornaments':{'events':[{'start_s':.6,'end_s':.8,'kind':'meend_like'},{'start_s':3.6,'end_s':4.1,'kind':'meend_like'}]}},
                vocalists={'segments':[{'start_s':.5,'end_s':2.5},{'start_s':3.5,'end_s':5.5}]})

def sidecar():
    return {'version':1,'source':'user_provided','recording_sha256':SHA,
            'review':{'reviewer':'fixture reviewer','method':'fixture listening','independent_listening':True},
            'lines':[{'id':'l1','start_s':.5,'end_s':2.5,'tokens':[
                {'id':'w1','text':'PRIVATE_TEST_TEXT','start_s':.5,'end_s':1.,'reviewed':True},
                {'id':'w2','start_s':1.,'end_s':2.5}]},
                {'id':'l2','start_s':3.5,'end_s':5.5,'tokens':[{'id':'w3','syllables':1,'reviewed':True},{'id':'w4','syllables':3}]},
                {'id':'l3','start_s':7.,'end_s':8.,'tokens':[{'id':'w5'}]}]}

class V22V24Tests(unittest.TestCase):
    def test_alignment_and_abstention(self):
        r=lyric.build(fixture(),sidecar());self.assertEqual(r['reviewed_word_count'],1)
        self.assertEqual(r['unverified_word_count'],1);self.assertEqual(r['proposed_word_count'],2)
        self.assertAlmostEqual(r['spans'][2]['end_s'],4.)
        self.assertEqual(r['lines'][2]['status'],'abstained_insufficient_vocal_proxy')
        self.assertNotIn('PRIVATE_TEST_TEXT',json.dumps(r))
        self.assertEqual(lyric.build(fixture())['status'],'no_user_supplied_lyrics')
        s=sidecar();s['recording_sha256']='b'*64
        with self.assertRaises(ValueError):lyric.build(fixture(),s)
        s=sidecar();del s['review'];self.assertEqual(lyric.build(fixture(),s)['reviewed_word_count'],0)
        s=sidecar();del s['lines'][0]['tokens'][1]['end_s']
        with self.assertRaises(ValueError):lyric.build(fixture(),s)

    def test_retrieval(self):
        cards=knowledge.load_cards();self.assertGreater(len(cards),20)
        self.assertEqual(knowledge.retrieve(cards,'Yaman')[0]['title'],'Yaman')
        self.assertEqual(knowledge.retrieve(cards,'zzzz-nohits'),[])
        self.assertEqual(knowledge.retrieve(cards,'sam taal'),knowledge.retrieve(cards,'taal sam'))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cards.json';p.write_text(json.dumps({'version':1,'cards':[{'id':'example','title':'Example','topics':'unique','summary':'A synthetic summary.','tradition':'cross-cultural','source':{'title':'example','locator':'local','author':'test','rights_basis':'original'}}]}))
            with self.assertRaises(ValueError):knowledge.load_cards(p)
            v=json.loads(p.read_text());v['cards'][0]['user_authorized']=True;p.write_text(json.dumps(v))
            self.assertEqual(knowledge.retrieve(knowledge.load_cards(p),'unique')[0]['source_status'],'user_attributed_not_reverified')

    def test_integrated_review_gate_and_claims(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'lyrics.json';p.write_text(json.dumps(sidecar()));r=fixture()
            musicology.apply(r,storytelling=True,lyrics=p)
            g=r['musical_evidence_graph_v21'];self.assertEqual(g['coverage']['verified_lyric_events'],1)
            self.assertEqual(g['coverage']['unverified_lyric_events'],3)
            self.assertEqual(sum(e['relation']=='ornament_word_overlap' for e in g['edges']),1)
            self.assertNotIn('PRIVATE_TEST_TEXT',json.dumps(r))
            claims=r['music_reasoning_v24']['claims'];self.assertTrue(claims)
            self.assertTrue(any('reviewed lyric token overlaps' in c['statement'] for c in claims))
            for c in claims:
                self.assertFalse(c['confirmed']);self.assertTrue(all(pointer(r,l) is not None for l in c['evidence_locators']))
                self.assertTrue(all(pointer(r,k['locator']) is not None for k in c['knowledge_citations']))
            self.assertEqual(reasoning.build(r),r['music_reasoning_v24'])
            json.dumps(r,allow_nan=False)

    def test_reasoning_candidate_and_missing_evidence(self):
        self.assertEqual(reasoning.build({})['status'],'insufficient_evidence')
        r={'raga_intelligence_v197':{'relationship':'strict_raga_compatible_hypothesis','selected_raga':'Fixture'}}
        self.assertIn('Fixture',reasoning.build(r)['claims'][0]['statement'])
