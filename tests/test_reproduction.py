import ast,json,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from reproduce import ROOT,ORIGINAL,MAP,RAW,ACTUAL,extract,verify_inputs,validate_timing

class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.functions=extract(ORIGINAL/'alan/a1_analysis.py',['_pairwise_finite_vectors','_pearson_correlation','_rank_average_ties','_spearman_correlation','compute_noise_tone_spatial_similarity','strongest_contiguous_finite_window','compute_uprobe_noise_tone_similarity'])
    def test_imported_bytes(self):
        self.assertEqual(verify_inputs(),len(json.loads((ROOT/'data/INPUT_MANIFEST.json').read_text())['files']))
    def test_complete_timing_and_trial_identity(self):
        results=validate_timing(json.loads((ROOT/'data/sessions.json').read_text()))
        self.assertEqual(len(results),14);self.assertEqual(sum(r['trials'] for r in results),17654)
    def test_stimulus_bijection_preserves_noise(self):
        self.assertEqual([MAP[c] for c in RAW],ACTUAL)
        self.assertEqual(sorted(MAP.values()),list(range(1,16)));self.assertEqual(MAP[15],15)
    def test_signed_window_ties_and_nonfinite_gap(self):
        w=self.functions['strongest_contiguous_finite_window']
        np.testing.assert_array_equal(w([1,1,1],[0,1,2],2),[0,1])
        np.testing.assert_array_equal(w([-5,2,1,1],[0,1,2,3],2),[1,2])
        np.testing.assert_array_equal(w([5,np.nan,1,1],[0,2,3],2),[2,3])
    def test_best_denominator_boundary(self):
        # 1.2 versus 1.0 fails; 1.25 versus 1.0 meets the original 20%-of-best rule.
        for best,expected in [(1.2,False),(1.25,True)]:
            e=np.full((15,23),.1);e[0]=best;e[1]=1;e[14]=np.linspace(.1,1,23)
            v=self.functions['compute_uprobe_noise_tone_similarity']({'events':np.arange(1,16),'channels':np.arange(23),'energy':e,'mean_energy':e},tone_events=np.arange(1,15),responsive_fraction=.4,clear_best_min_margin=.2,effective_tone_fraction=.9)
            self.assertEqual(v['has_clear_best_tone'],expected);self.assertEqual(len(v['responsive_indices']),10)
    def test_fraction_rounds_up_to_ten(self):
        e=np.tile(np.arange(23,dtype=float),(15,1))
        v=self.functions['compute_uprobe_noise_tone_similarity']({'events':np.arange(1,16),'channels':np.arange(23),'energy':e,'mean_energy':e},tone_events=np.arange(1,15),responsive_fraction=.4)
        np.testing.assert_array_equal(v['responsive_indices'],np.arange(13,23))
    def test_portable_entrypoints_have_no_internal_paths(self):
        for name in ['reproduce.py','render.py']:
            source=(ROOT/'scripts'/name).read_text()
            self.assertNotIn('/home/',source);self.assertNotIn('ssh ',source)
            ast.parse(source)
if __name__=='__main__':unittest.main()
