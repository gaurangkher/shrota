import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np
from shrota.corpus_manager import assemble, normalize_artist
from shrota.saraga import convert,parse_annotations
from shrota.saraga_fetch import metadata_inventory
from shrota.tonic_model import features_v2,DIM_V2,load,rank

class CorpusV16Tests(unittest.TestCase):
    def fixture(self,root,rows,license='CC BY 4.0'):
        root.mkdir(); records=[]
        for i,(rid,artist,split,sa_source) in enumerate(rows):
            h=np.repeat(120*2**(np.array([0,2,4,7,0])/12),40)+i*.1
            p=root/(str(i)+'.npz');np.savez(p,times=np.arange(len(h))*.01,hz=h)
            records.append(dict(id=rid,artist=artist,split=split,sa_hz=120,sa_source=sa_source,raga='Yaman',file=p.name,feature_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        m=root/'manifest.json';m.write_text(json.dumps(dict(source=root.name,license=license,complete=True,recordings=records)));return m

    def test_alias_protects_test_and_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m=self.fixture(p/'a',[('a','Kumar_Gandharv','train','supplied_reference'),('b','Kumar Gandharva','validation','supplied_reference'),('c','Artist C','train','supplied_reference'),('d','Artist D','test','supplied_reference')])
            result=assemble([m],p/'view.json',task='tonic');self.assertEqual(result['counts'],{'validation':2,'train':1,'test':1});self.assertEqual(len(result['split_changes']),1)
            self.assertEqual(result['recordings'][0]['artist'],'kumar gandharva')
            self.assertEqual(json.loads(m.read_text())['recordings'][0]['split'],'train')
            self.assertTrue((p/result['recordings'][0]['file']).is_file())

    def test_multisource_guard_and_nongold(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m=self.fixture(p/'a',[('a','A','train','supplied_reference'),('b','B','validation','supplied_reference'),('c','C','test','supplied_reference'),('d','D','train','derived_saraga')]);n=self.fixture(p/'b',[('a','A','test','supplied_reference')],license='CC BY-NC-SA 4.0')
            a=assemble([m],p/'view.json',task='tonic');self.assertEqual(a['excluded'][0]['reason'],'not_reference_sa');self.assertEqual(len(a['recordings']),3)
            audit=assemble([m,n],p/'audit.json');self.assertEqual(len(audit['duplicates']),1);self.assertFalse(audit['complete']);self.assertEqual(audit['recordings'][0]['split'],'test')
            with self.assertRaisesRegex(ValueError,'reviewed-crosswalk'):assemble([m,n],p/'blocked.json',task='tonic')

    def test_saraga_native_annotations(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);root=p/'raw';root.mkdir();base=root/'rec';t=np.arange(1000)*.0044;np.savetxt(base.with_suffix('.pitch.txt'),np.c_[t,150+np.sin(t)])
            for suffix,content in [('.ctonic.txt','151.5'),('.sama-manual.txt','0.1\n2.3'),('.mphrases-manual.txt','0.1\t2\t1.0\tSrg\n1.2\t0\t0.5\tSr'),('.sections-manual-p.txt','0,1,3,Alap'),('.tempo-manual.txt','-1,-1,-1,-1,0,1\n120,0.5,4,8,1,4')]:base.with_suffix(suffix).write_text(content)
            idx=p/'idx.csv';idx.write_text('mbid,artist,pitch,raga\n12345678-1234-1234-1234-123456789abc,Artist,rec.pitch.txt,Yaman|Yaman Kalyan\n')
            result=convert(idx,root,p/'corpus');r=result['recordings'][0];self.assertEqual(r['sa_source'],'derived_saraga');self.assertIsNone(r['raga']);self.assertEqual(r['annotations']['tempo'][0]['matras_per_minute'],None);self.assertTrue(r['annotations']['phrases'][0]['representative_raga']);self.assertFalse(r['annotations']['phrases'][1]['representative_recording']);self.assertEqual(len(r['ragas']),2)
            with self.assertRaises(ValueError):
                (root/'invalid.txt').write_text('3\n1');parse_annotations('sama',root/'invalid.txt')
            base.with_suffix('.sama-manual.txt').write_text('-1')
            bad=convert(idx,root,p/'quarantined');self.assertEqual(bad['annotation_error_counts'],{'sama':1});self.assertNotIn('sama',bad['recordings'][0]['annotations']);self.assertEqual(len(bad['recordings']),1)

    def test_metadata_album_fallback_and_audio_exclusion(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);z=p/'metadata.zip';mbid='12345678-1234-1234-1234-123456789abc';artist={'mbid':mbid,'name':'Artist'}
            m=dict(mbid=mbid,artists=[dict(artist=artist,lead=False)],album_artists=[artist],raags=[dict(name='Yaman')]);prefix='repo/dataset/hindustani/release/rec/rec'
            with zipfile.ZipFile(z,'w') as f:
                f.writestr(prefix+'.json',json.dumps(m));f.writestr(prefix+'.ctonic.txt','150');f.writestr(prefix+'.mp3','not read')
            rows,ex,n,cov=metadata_inventory(z,p/'raw');self.assertEqual(n,1);self.assertEqual(rows[0]['artist_source'],'single_album_artist_also_credited');self.assertEqual(cov,{'tonic':1});self.assertFalse(list((p/'raw').rglob('*.mp3')))

    def test_v2_equivariance_and_compatibility(self):
        h=np.tile(np.repeat(165*2**(np.array([0,2,4,7,11,0])/12),40),7);x=features_v2(h);self.assertEqual(x.shape,(12,DIM_V2));np.testing.assert_allclose(np.roll(x,1,axis=0),features_v2(h*2**(1/12)),atol=.03)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.json';p.write_text(json.dumps(dict(version=2,weights=[0.]*DIM_V2,fusion_weight=.5)));self.assertAlmostEqual(float(rank(h,load(p)).sum()),1.)

if __name__=='__main__':unittest.main()
