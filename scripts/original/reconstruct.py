"""Frozen independent reconstruction; UPROBE whole-contact exploratory only."""
import csv,json,sys,itertools,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def corr(a,b):
 a=np.asarray(a);b=np.asarray(b)
 if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite correlation input')
 return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else float('nan')
def group(v):
 v=np.asarray(v);rng=np.random.RandomState(20261023)
 boot=v[rng.randint(0,len(v),(100000,len(v)))].mean(1)
 signs=np.array(list(itertools.product([-1,1],repeat=len(v))));null=(signs*v).mean(1)
 return {'n':len(v),'mean_r':float(v.mean()),'CI95':np.percentile(boot,[2.5,97.5]).tolist(),'p_exact_two_sided':float(np.mean(np.abs(null)>=abs(v.mean())-1e-14)),'null':'mean penetration r=0 with sign symmetry','unit':'penetration, not animal or trial','sign_patterns':signs.tolist(),'null_means':null.tolist()}
def main(root):
 root=Path(root); inp=root/'reports/energy_v1';out=root/'reports/reconstruction_v1';out.mkdir(parents=True,exist_ok=False)
 gate=json.loads((inp/'ENERGY_GATE.json').read_text());assert gate['pass'] and gate['n_saved']==11
 rows=list(csv.DictReader((root/'reports/fig5_session_candidates.csv').open()));records=[];all_e={}
 for r in rows:
  sid=r['session_id']; n=64 if r['probe']=='DiSc' else 23
  es=list(csv.DictReader((inp/(sid+'_energy.csv')).open()));en=np.array([float(v['mean_energy']) for v in es]).reshape(15,n);all_e[sid]=en
  assert np.isfinite(en).all()
  strength=np.sort(en[:14],axis=1)[:,-16:].mean(1) if n==64 else en[:14].mean(1)
  order=np.argsort(strength,kind='stable'); clear=bool(strength[order[-2]]>0 and strength[order[-1]]>=1.2*strength[order[-2]])
  rec={'session':sid,'probe':r['probe'],'prefix_group':sid[:2]+' (candidate animal grouping; not authenticated)','r_bbn_mean14':corr(en[14],en[:14].mean(0)),'best_event':int(order[-1]+1),'clear20pct':clear,'contacts':n,'inclusion':'UNVERIFIED_CANDIDATE','sync':'UNRESOLVED' if sid=='sd27005' else 'saved metadata only','status':'INDEPENDENT RECONSTRUCTION' if n==64 else 'EXPLORATORY WHOLE-CONTACT; FIGURE5F REPRODUCTION WITHHELD'}
  records.append(rec)
  with (out/(sid+'_tone_profiles.csv')).open('w') as f:
   w=csv.writer(f);w.writerow(['event','r_bbn','mean_strength','clear20pct']);w.writerows([[i+1,corr(en[14],en[i]),strength[i],clear] for i in range(14)])
 with (out/'penetration_correlations.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 gs={p:group([r['r_bbn_mean14'] for r in records if r['probe']==p]) for p in ['DiSc','UPROBE']}
 for p,target in [('DiSc',(.802,[.740,.858],.031)),('UPROBE',(.863,[.759,.947],.008))]:
  gs[p]['published_target']={'mean':target[0],'CI':target[1],'p':target[2]};gs[p]['mean_difference_from_target']=gs[p]['mean_r']-target[0]
  gs[p]['status']='PROVISIONAL; original workflow not recovered' if p=='DiSc' else 'EXPLORATORY; missing original mask and unresolved sd27005 sync'
 (out/'group_statistics.json').write_text(json.dumps(gs,indent=2)+'\n')
 fig,axs=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
 for row,p in enumerate(['DiSc','UPROBE']):
  rs=[r for r in records if r['probe']==p]; example=rs[0];e=all_e[example['session']];ax=axs[row,0]
  if p=='DiSc':data=e[14].reshape(8,8).T;im=ax.imshow(data,aspect='auto',cmap='viridis');ax.set(xlabel='Direction index (0–7)',ylabel='Depth contact index (0–7)')
  else:data=e.T;im=ax.imshow(data,aspect='auto',cmap='viridis');ax.set(xlabel='Event index 1–14; BBN=15',ylabel='Contact index (0–22)');ax.set_xticks([0,4,9,14]);ax.set_xticklabels([1,5,10,15])
  fig.colorbar(im,ax=ax,label='Δ mean |MUA| (source units)');ax.set_title(('A' if row==0 else 'D')+'  '+example['session'])
  ax=axs[row,1];ax.plot(range(1,15),[corr(e[14],x) for x in e[:14]],'o-',label='BBN–tone r');ax.axhline(0,color='.6',lw=.7);ax.set(xlabel='Tone event index',ylabel='Pearson r',ylim=(-1.05,1.05),title=('B' if row==0 else 'E')+'  Whole-contact spatial correlation')
  ax=axs[row,2];g=gs[p]
  for i,r in enumerate(rs):ax.scatter(i,r['r_bbn_mean14'],facecolor='black' if r['clear20pct'] else 'white',edgecolor='black')
  ax.axhline(g['mean_r'],color='black');ax.axhspan(*g['CI95'],color='.8',alpha=.5);ax.set(xticks=range(len(rs)),xticklabels=[r['session'] for r in rs],ylabel='BBN versus mean14tones r',ylim=(-1,1),title=('C' if row==0 else 'F*')+'  n='+str(len(rs))+', mean='+format(g['mean_r'],'.3f'));ax.tick_params(axis='x',rotation=70,labelsize=8)
 fig.suptitle('Provisional independent reconstruction | F*: whole-contact exploratory; authentic UPROBE mask unavailable',fontsize=13)
 fig.savefig(str(out/'fig5_provisional.png'),dpi=180);plt.close(fig)
 print(json.dumps({p:{k:v for k,v in g.items() if k not in ['sign_patterns','null_means']} for p,g in gs.items()},indent=2))
if __name__=='__main__':main(*sys.argv[1:])
