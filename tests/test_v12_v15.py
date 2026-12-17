import csv
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from shrota.indraga import convert,read_pitch
from shrota.annotator import ReviewStore,sha,validate_annotation
from shrota.song_benchmark import evaluate

class NewTracks(unittest.TestCase):
    def test_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); rows=[]
            for label in ('Yaman','Bhairav'):
                for i in range(5):
                    rid=f'{label}{i}';h=np.tile(np.repeat(150*2**(np.array([0,2,4,7,11])/12),30),10)+i*.1+(label=='Bhairav')*4
                    np.savez(p/(rid+'.npz'),rmvpe=h)
                    rows.append(dict(id=rid,raga=label,artist=f'{label} artist {i}',feature=rid+'.npz',sa_hz=150))
            rows.append(dict(id='missing',raga='Rare',artist='',feature='missing.npz',sa_hz=''))
            with (p/'rows.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            d=convert(p/'rows.csv',p,p/'out','rmvpe');self.assertTrue(d['complete']);self.assertEqual(d['counts']['selected'],10)
            self.assertEqual(d['excluded'][0]['reason'],'missing_artist')
            for r in d['recordings']:
                with np.load(p/'out'/r['file'],allow_pickle=False) as z:self.assertAlmostEqual(z['times'][1],.01)
            self.assertEqual(len({r['artist'] for r in d['recordings']}),10)
    def test_pickle_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.npy';np.save(p,{'rmvpe':np.ones(110)*150})
            with self.assertRaises(ValueError):read_pitch(p,'rmvpe')
            self.assertEqual(len(read_pitch(p,'rmvpe',True)[1]),110)
    def test_blind_review_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);audio=p/'song.wav';audio.write_bytes(b'fixture');digest=sha(audio)
            (p/'report.json').write_text(json.dumps(dict(source_sha256=digest,duration_s=10,melody=dict(sa_hz=150))))
            manifest=p/'queue.json';manifest.write_text(json.dumps(dict(version=1,songs=[dict(id='song',title='Song',domain='fusion',status='pending_review',report='report.json',documentary_raga_lead=['secret'])])))
            s=ReviewStore(manifest,p,p/'reviews');q=s.queue()[0];self.assertTrue(q['ready']);self.assertNotIn('documentary_raga_lead',q)
            data=dict(id='song',reviewer='r1',review_method='listening with tanpura',blind=True,recording_sha256=digest,annotation={'sa_hz':150})
            with self.assertRaises(ValueError):s.submit(dict(data,blind=False))
            s.submit(data)
            with self.assertRaises(FileExistsError):s.submit(data)
            out=p/'export.json';s.export({'song':{'reviewer':'r1','rationale':'Independent review checked'}},out)
            self.assertEqual(evaluate(out)['reviewed'],1)
            audio.write_bytes(b'changed');self.assertFalse(s.queue()[0]['ready'])
    def test_invalid_segments(self):
        with self.assertRaises(ValueError):validate_annotation({'segments':[{'start_s':1,'end_s':11,'ragas':['Yaman']}]},10)
        with self.assertRaises(ValueError):validate_annotation({'sa_hz':True},10)

if __name__=='__main__':unittest.main()
