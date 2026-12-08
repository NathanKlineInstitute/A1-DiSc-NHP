"""Release data invariants and comparison against the independently frozen result."""
import hashlib,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reproduce import ROOT,MAP,RAW,ACTUAL,rows,verify_inputs,validate_timing

class FinalDataTests(unittest.TestCase):
    def test_only_one_final_dataset_per_session(self):
        sessions=json.loads((ROOT/'data/sessions.json').read_text())
        self.assertEqual(len(sessions),14)
        expected={s['session']+'_features.npz' for s in sessions}
        self.assertEqual({p.name for p in (ROOT/'data/processed').iterdir()},expected)
        self.assertEqual(sum(s['trials'] for s in sessions),17654)
        self.assertEqual(sum(s['probe']=='DiSc' for s in sessions),6)
        self.assertEqual(sum(s['probe']=='UPROBE' for s in sessions),8)
        self.assertFalse((ROOT/'data/historical').exists());self.assertFalse((ROOT/'data/corrected').exists())
    def test_workflow_loads_only_final_features(self):
        for name in ['reproduce.py','render.py']:
            source=(ROOT/'scripts'/name).read_text()
            for obsolete in ['data/historical','data/corrected','MUA_TTL_trial_energy']:
                self.assertNotIn(obsolete,source)
        for s in json.loads((ROOT/'data/sessions.json').read_text()):
            self.assertEqual(s['features'],'data/processed/'+s['session']+'_features.npz')
    def test_all_input_and_field_hashes(self):
        verify_inputs()
        identities=json.loads((ROOT/'data/FIELD_IDENTITIES.json').read_text())
        fields={'energy','trial_energy','trial_baseline','trial_response','raw_events','actual_events','analysis_onset_seconds','time_ms','mean_contact_waveform','contact_indices0'}
        for s in json.loads((ROOT/'data/sessions.json').read_text()):
            p=ROOT/s['features'];self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),s['features_sha256'])
            with np.load(str(p),allow_pickle=False) as z:
                self.assertEqual(set(z.files),fields)
                for k in z.files:
                    a=z[k];ref=identities[s['session']][k]
                    self.assertEqual(list(a.shape),ref['shape']);self.assertEqual(str(a.dtype),ref['dtype'])
                    self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest(),ref['sha256'])
                    self.assertTrue(np.isfinite(a).all())
                np.testing.assert_array_equal(z['trial_response']-z['trial_baseline'],z['trial_energy'])
    def test_sd27005_final_timing_and_identity(self):
        z=np.load(str(ROOT/'data/processed/sd27005_features.npz'),allow_pickle=False)
        timing=[x for x in rows(ROOT/'data/timing/uprobe_events.csv') if x['session']=='sd27005']
        onset=np.array([int(x['analysis_onset_index']) for x in timing]);raw=np.array([int(x['raw_ev2_sample_index']) for x in timing]);mua=np.array([int(x['validated_neural_onset_index']) for x in timing])
        np.testing.assert_array_equal(onset,mua);np.testing.assert_array_equal(z['analysis_onset_seconds'],onset/2000.)
        self.assertEqual(int((onset-raw==-1).sum()),617);self.assertEqual(int((onset-raw==-2).sum()),495)
        np.testing.assert_array_equal(z['raw_events'],np.resize(RAW,1112));np.testing.assert_array_equal(z['actual_events'],np.resize(ACTUAL,1112))
        # Incorrect old onsets cannot appear in the canonical timing.
        self.assertFalse(np.any(np.isclose(z['analysis_onset_seconds'],(raw-8744)/2000.,rtol=0,atol=1e-9)))
    def test_equivalent_outputs_after_migration(self):
        supplied=os.environ.get('JNE_REPRODUCTION_RESULTS')
        with tempfile.TemporaryDirectory(prefix='jne-figure5-test-') as tmp:
            out=Path(supplied) if supplied else Path(tmp)/'results'
            if not supplied:
                env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
                subprocess.run([sys.executable,str(ROOT/'scripts/reproduce.py'),'--output',str(out)],env=env,check=True,stdout=subprocess.PIPE)
            result=json.loads((out/'validation.json').read_text())
            self.assertEqual(result['input_manifest_sha256'],hashlib.sha256((ROOT/'data/INPUT_MANIFEST.json').read_bytes()).hexdigest())
            self.assertTrue(result['pass']);self.assertEqual(len(result['numerical_checks']),1506)
            self.assertTrue(all(x['pass'] for x in result['numerical_checks']))
            self.assertEqual(result['total_trials'],17654)
            # Numeric comparisons and rendering remain distinct outcomes.
            if os.environ.get('JNE_REQUIRE_PIXEL_EXACT')=='1':
                self.assertTrue(result['rendering']['png_pixel_exact'])
            self.assertIsInstance(result['rendering']['png_pixel_exact'],bool)
if __name__=='__main__':unittest.main()
