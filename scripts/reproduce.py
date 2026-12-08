"""Reproduce Figure 5 from the final processed trial features.

Original numerical functions are extracted unchanged from preserved source.
Reference outputs are read only after all estimates have been calculated.
"""
import argparse, ast, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / 'scripts/original'
FREQ = [354,500,707,1000,1414,2000,2828,4000,5656,8000,11312,16000,22624,32000]
RAW = [2,3,4,5,6,7,8,9,10,11,12,13,14,15,1]
ACTUAL = [8,13,2,9,3,14,4,12,7,11,6,10,5,15,1]
MAP = dict(zip(RAW, ACTUAL))
def rows(p):
    with Path(p).open() as f: return list(csv.DictReader(f))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')
def write_csv(p, records):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def extract(path, names, extra=None):
    tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert len(nodes)==len(names)
    env={'np':np}
    if extra:env.update(extra)
    module=ast.parse('');module.body=nodes
    exec(compile(module,str(path),'exec'),env)
    return env

def verify_inputs():
    manifest=json.loads((ROOT/'data/INPUT_MANIFEST.json').read_text())
    for x in manifest['files']:
        assert sha(ROOT/x['destination'])==x['sha256'],x['destination']
    return len(manifest['files'])

def validate_timing(sessions):
    events=rows(ROOT/'data/timing/uprobe_events.csv');checks=[]
    for s in sessions:
        sid=s['session'];z=np.load(str(ROOT/s['features']),allow_pickle=False)
        ev=z['raw_events'];actual=z['actual_events'];t=z['time_ms'];n=len(ev)
        assert n==s['trials'] and z['trial_energy'].shape==(n,s['contacts'])
        assert np.isfinite(z['trial_energy']).all() and np.all(np.diff(z['analysis_onset_seconds'])>0)
        assert np.array_equal(z['trial_response']-z['trial_baseline'],z['trial_energy'])
        assert np.array_equal(z['contact_indices0'],np.arange(s['contacts']))
        assert np.array_equal(actual,np.resize(ACTUAL,n))
        assert np.array_equal(np.diff(t),np.full(len(t)-1,.5))
        assert np.count_nonzero((t>=0)&(t<=50))==101
        assert np.count_nonzero((t>=-50)&(t<=-10))==81
        if s['probe']=='DiSc':
            assert np.array_equal(ev,actual)
            checks.append({'session':sid,'trials':n,'status':'actual stimulus cycle and relative-time grid verified; absolute acoustic delay unverified'})
            continue
        es=[x for x in events if x['session']==sid];assert len(es)==n
        assert np.array_equal(ev,np.resize(RAW,n))
        for i,x in enumerate(es):
            assert int(x['row0'])==i and int(x['raw_ev2_code'])==ev[i]
            assert int(x['actual_stimulus_code'])==MAP[ev[i]]==actual[i]
            raw=int(x['raw_ev2_sample_index']);mua=int(x['validated_neural_onset_index']);used=int(x['analysis_onset_index'])
            assert abs(z['analysis_onset_seconds'][i]*2000-used)<1e-6
            assert mua-raw in [-1,-2]
            if sid=='sd27005':assert used==mua
            else:assert raw-used==1 and abs(used-mua)<=1
        checks.append({'session':sid,'trials':n,'status':'event-specific MUA TTL' if sid=='sd27005' else 'EV2-1; within one sample of MUA TTL'})
    assert len(events)==8542
    special=[e for e in events if e['session']=='sd27005'];assert len(special)==1112
    offsets=[int(x['analysis_onset_index'])-int(x['raw_ev2_sample_index']) for x in special]
    assert offsets.count(-1)==617 and offsets.count(-2)==495
    return checks

def main(out):
    started=time.monotonic();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    verified=verify_inputs();sessions=json.loads((ROOT/'data/sessions.json').read_text())
    timing=validate_timing(sessions);write_json(out/'timing_validation.json',{'pass':True,'sessions':timing})
    functions=extract(ORIGINAL/'alan/a1_analysis.py',['_pairwise_finite_vectors','_pearson_correlation','_rank_average_ties','_spearman_correlation','compute_noise_tone_spatial_similarity','strongest_contiguous_finite_window','compute_uprobe_noise_tone_similarity'])
    helpers={p:extract(ORIGINAL/('figure5.py' if p=='DiSc' else 'alan/analyze_uprobe_noise_similarity_group.py'),['bootstrap_mean_ci','exact_sign_flip_pvalue']) for p in ['DiSc','UPROBE']}
    corr=extract(ORIGINAL/'reconstruct.py',['corr'])['corr']
    arrays={};penetrations=[];masks=[];uncertainty=[];groups={};computed={};metrics=[]
    for s in sessions:
        sid=s['session'];probe=s['probe'];z=np.load(str(ROOT/s['features']),allow_pickle=False)
        tr=z['trial_energy'].copy();ev=z['raw_events'].copy();energy=z['energy'].copy()
        raw_energy=energy.copy();actual_ev=z['actual_events'].copy()
        if probe=='UPROBE':
            for raw,actual in MAP.items():energy[actual-1]=raw_energy[raw-1]
        means=np.array([tr[actual_ev==c].mean(0) for c in range(1,16)])
        err=float(np.max(abs(means-energy)));assert err<1e-10
        inp={'events':np.arange(1,16),'channels':np.arange(s['contacts']),'energy':energy,'mean_energy':energy}
        if probe=='UPROBE':v=functions['compute_uprobe_noise_tone_similarity'](inp,tone_events=np.arange(1,15),responsive_fraction=.4,clear_best_min_margin=.2,effective_tone_fraction=.9)
        else:v=functions['compute_noise_tone_spatial_similarity'](inp,tone_events=np.arange(1,15),best_tone_score='top_fraction_mean',best_tone_top_fraction=.25,clear_best_min_margin=.2,effective_tone_fraction=.9)
        r_tone=v['noise_tone_correlations'] if probe=='DiSc' else v['raw_noise_tone_correlations']
        prefix='final__'+sid+'__';arrays[prefix+'energy']=energy
        for k in ['tone_response_scores','noise_mean_tone_correlation','top_two_relative_margin','has_clear_best_tone']:arrays[prefix+k]=np.asarray(v[k])
        arrays[prefix+'r_tone']=r_tone
        # Preserve original raw-code iteration and RNG stream before relabeling CIs.
        rng=np.random.RandomState(20261024);ci={}
        for raw in range(1,15):
            a=tr[ev==raw];b=tr[ev==15];boots=[]
            for j in range(2000):boots.append(corr(a[rng.randint(len(a),size=len(a))].mean(0),b[rng.randint(len(b),size=len(b))].mean(0)))
            assert np.isfinite(boots).all()
            ci[MAP[raw] if probe=='UPROBE' else raw]=np.nanpercentile(boots,[2.5,97.5])
        for t in range(14):
            mask=np.asarray(v['responsive_indices'],dtype=int) if probe=='UPROBE' else np.argsort(energy[t],kind='stable')[-16:]
            trial=tr[actual_ev==t+1]
            if probe=='UPROBE':
                weights=np.zeros(s['contacts']);weights[mask]=(energy[t,mask]>0)/len(mask);values=np.dot(trial,weights)
            else:values=trial[:,mask].mean(1)
            sem=float(values.std(ddof=1)/np.sqrt(len(values)))
            assert abs(values.mean()-v['tone_response_scores'][t])<1e-10
            masks.append({'analysis':'final','session':sid,'probe':probe,'tone_code':t+1,'selected_indices0':json.dumps(mask.tolist()),'selected_n':len(mask)})
            uncertainty.append({'session':sid,'probe':probe,'tone_actual_code':t+1,'strength':float(v['tone_response_scores'][t]),'conditional_trial_SEM':sem,'r':float(r_tone[t]),'r_CI95_low':float(ci[t+1][0]),'r_CI95_high':float(ci[t+1][1]),'n_trials':len(trial),'n_selected':len(mask)})
        penetrations.append({'analysis':'final','id':s['short_id'],'session':sid,'probe':probe,'r':float(v['noise_mean_tone_correlation']),'clear':bool(v['has_clear_best_tone']),'margin_best_denominator':float(v['top_two_relative_margin']),'best_actual_frequency_hz':FREQ[int(v['numerical_best_tone_event'])-1],'runner_actual_frequency_hz':FREQ[int(v['second_best_tone_event'])-1]})
        computed[sid]=v;metrics.append({'session':sid,'mean_from_trials_max_abs_error':err});print('Computed',sid,flush=True)
    for probe in ['DiSc','UPROBE']:
        ss=[s['session'] for s in sessions if s['probe']==probe];vector=np.array([computed[s]['noise_mean_tone_correlation'] for s in ss]);h=helpers[probe]
        clear=[s for s in ss if computed[s]['has_clear_best_tone']]
        groups[probe]={'n':len(ss),'sessions':ss,'mean_r':float(vector.mean()),'CI95':list(h['bootstrap_mean_ci'](vector)),'p_exact_two_sided':float(h['exact_sign_flip_pvalue'](vector)),'clear_sessions':clear,'clear_count':len(clear)}
    # Compare independently computed values against the final reference tables.
    checks=[]
    def ck(name,ok,error=None):
        checks.append({'check':name,'pass':bool(ok),'max_abs_error':error});assert ok,name
    ref=np.load(str(ROOT/'data/reference/figure_data.npz'),allow_pickle=False)
    for k,a in arrays.items():
        b=ref[k];err=float(np.max(abs(a.astype(float)-b.astype(float))))
        ck('array:'+k,np.allclose(a,b,rtol=0,atol=1e-10 if k.endswith(('energy','scores')) else 1e-12),err)
    rr=rows(ROOT/'data/reference/uncertainty.csv')
    for r in uncertainty:
        target=next(x for x in rr if x['session']==r['session'] and int(x['tone_actual_code'])==r['tone_actual_code'])
        for k in ['strength','conditional_trial_SEM','r','r_CI95_low','r_CI95_high']:
            err=abs(r[k]-float(target[k]));ck('%s:%s:%s'%(r['session'],r['tone_actual_code'],k),err<(1e-10 if k in ['strength','conditional_trial_SEM'] else 1e-12),err)
        ck('trial_count:'+r['session']+str(r['tone_actual_code']),r['n_trials']==int(target['n_trials']))
    pref=rows(ROOT/'data/reference/penetration_results.csv')
    for r in penetrations:
        target=next(x for x in pref if x['analysis']=='final' and x['session']==r['session'])
        for k in ['best_actual_frequency_hz','runner_actual_frequency_hz']:
            ck('frequency:'+r['session']+':'+k,r[k]==int(target[k]))
        ck('margin:'+r['session'],abs(r['margin_best_denominator']-float(target['margin_best_denominator']))<1e-12)
    mr=rows(ROOT/'data/reference/contact_masks.csv')
    for m in masks:
        target=next(x for x in mr if x['analysis']=='final' and x['session']==m['session'] and x['tone_code']==str(m['tone_code']))
        ck('mask:'+m['session']+str(m['tone_code']),json.loads(m['selected_indices0'])==json.loads(target['selected_indices0']))
    gr=json.loads((ROOT/'data/reference/group_results.json').read_text())['final']
    for probe,g in groups.items():
        for k in ['mean_r','CI95','p_exact_two_sided']:ck('group:'+probe+':'+k,np.allclose(g[k],gr[probe][k],rtol=0,atol=1e-12))
        ck('clear:'+probe,g['clear_sessions']==gr[probe]['clear_sessions'])
    np.savez_compressed(str(out/'figure_data.npz'),**arrays)
    write_csv(out/'penetration_results.csv',penetrations);write_csv(out/'contact_masks.csv',masks);write_csv(out/'uncertainty.csv',uncertainty);write_json(out/'group_results.json',{'final':groups})
    from render import render
    rendering=render(out)
    write_json(out/'validation.json',{'pass':True,'source_files_authenticated':verified,'input_manifest_sha256':sha(ROOT/'data/INPUT_MANIFEST.json'),'numerical_checks':checks,'trial_mean_checks':metrics,'sessions':14,'total_trials':sum(s['trials'] for s in sessions),'reference':'Figure 5 final numerical reference','elapsed_seconds':time.monotonic()-started,'rendering':rendering,'versions':{'python':sys.version,'numpy':np.__version__}})
    print('PASS',len(checks),'checks',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);main(p.parse_args().output)
