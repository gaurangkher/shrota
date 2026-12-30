import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from shrota import phase_tracker as phase, rhythm_v195 as v195, sam_model as sam
from shrota.provenance import sha256_file


class PhaseTrackerTests(unittest.TestCase):
    def test_fixed_chain_and_restart_without_fabrication(self):
        points=np.r_[np.arange(100,1900,300),np.arange(15000,16800,300)]
        scores=np.zeros(17000);scores[points]=.95
        evidence=np.zeros((len(points),len(phase.PERIODS)))
        evidence[:,np.argmin(abs(phase.PERIODS-300))]=1
        chains=phase.lattice(scores,points,evidence,evidence,np.ones(len(phase.PERIODS)),.6,0,0.)
        self.assertEqual(len(chains),2)
        np.testing.assert_array_equal(phase.peak_indices(chains),points)
        self.assertTrue(all(len(c)>=3 for c in chains))
        self.assertEqual(phase.lattice(scores,points[:2],evidence[:2],evidence[:2],np.ones(len(phase.PERIODS)),.6,2,0.),[])

    def test_adaptive_state_and_missing_cycle(self):
        points=np.r_[100,100+np.cumsum([300,310,320,330,680,350,360,370,380])]
        scores=np.zeros(int(points[-1]+10));scores[points]=.95
        r=np.zeros((len(points),len(phase.PERIODS)))
        for i,p in enumerate([300,300,310,320,330,340,350,360,370,380]):
            r[i,np.argmin(abs(phase.PERIODS-p))]=1
        chains=phase.lattice(scores,points,r,np.zeros_like(r),np.ones(len(phase.PERIODS)),.6,2,0.)
        self.assertTrue(set(phase.peak_indices(chains))<=set(points))
        self.assertTrue(chains)
        # No event generated for the unobserved cycle boundary.
        self.assertNotIn(points[4]+340,phase.peak_indices(chains))

    def test_tempo_changes_are_sustained_and_gap_aware(self):
        rows=[]
        for a,b in [(0,300),(300,600),(600,960),(960,1320)]:
            rows.append(dict(start=a,end=b,chain=0,period_s=(b-a)*.01,count="16"))
        self.assertEqual(v195.sustained_changes(rows)[0]["kind"],"possible_cycle_tempo_change")
        rows[2]["chain"]=1
        self.assertEqual(v195.sustained_changes(rows),[])


class HybridTests(unittest.TestCase):
    def fixture(self,root):
        base=dict(research_only=True,license=sam.LICENSE,culture="hindustani",source="demucs_drums",manifest_sha256=["synthetic"])
        weights=root/"weights.pt";weights.write_bytes(b"synthetic")
        sm=root/"sam.json";sm.write_text(json.dumps(dict(base,version=1,weights_sha256=sha256_file(weights),validation={"learned":{"threshold":.7}})))
        cm=root/"cycle.json";cm.write_text(json.dumps(dict(base,version="19.3b")))
        tm=root/"taal.json";tm.write_text(json.dumps(dict(base,version="19.3")))
        files={k:dict(file=p.name,sha256=sha256_file(p)) for k,p in
               {"sam_manifest":sm,"sam_weights":weights,"embedding":cm,"taal":tm}.items()}
        bundle=root/"bundle.json"
        bundle.write_text(json.dumps(dict(base,version="19.5",models=files,sam_threshold=.7,
               period_grid=phase.PERIODS.tolist(),period_prior=np.ones(len(phase.PERIODS)).tolist(),
               config=[0.,2,.25],validation_selected_method="phase")))
        return bundle,weights

    def test_research_gate_source_abstention_and_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle,weights=self.fixture(Path(tmp))
            report={"percussion_v19":{"source":"mix_proxy"},"rhythmic_structure":{"status":"pulse_only"}}
            orig=copy.deepcopy(report)
            with self.assertRaisesRegex(ValueError,"authorization"):
                v195.apply(report,bundle)
            result=v195.apply(report,bundle,allow_research_only=True)
            self.assertEqual(result["status"],"abstained_source_mismatch")
            self.assertFalse(result["taal_confirmed"])
            self.assertEqual({k:report[k] for k in orig},orig)
            weights.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                v195.verify_bundle(bundle)
