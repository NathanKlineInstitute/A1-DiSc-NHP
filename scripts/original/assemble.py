"""Publication assembly from frozen compact tables; no raw data or new estimation."""
import csv,json,hashlib,sys,shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
R=Path(__file__).resolve().parents[2];O=R/'reports/jne_fig5_publication_v1';S=json.loads((O/'frozen_specification.json').read_text());FREQ=S['frequency_hz']; FX=[format(f/1000,'.5g') for f in FREQ]
sys.path.insert(0,str(R/'analysis/jne_revision'))
from publication_common import save
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'lines.linewidth':.8,'pdf.fonttype':42})
def rows(p):return list(csv.DictReader((R/p).open()))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rec=rows('reports/reconstruction_v1/penetration_correlations.csv');ur=rows('reports/stimulus_sync_v1/relabel/frequency_correlations_magnitude.csv');ue=rows('reports/stimulus_sync_v1/relabel/frequency_energy.csv');us=json.loads((R/'reports/stimulus_sync_v1/relabel/penetration_summary.json').read_text())
groups={'DiSc':json.loads((R/'reports/reconstruction_v1/group_statistics.json').read_text())['DiSc'],'UPROBE':json.loads((R/'reports/alignment_impact_v1/group_summary.json').read_text())['MUA_TTL']}
D={};sources={}
for probe in ['DiSc','UPROBE']:
 for idx,sid in enumerate(S['sessions'][probe]):
  if probe=='DiSc':
   epath='reports/energy_v1/'+sid+'_energy.csv';upath='reports/extensions_v1/'+sid+'_trial_uncertainty.csv';er=rows(epath);qr=rows(upath);e=np.array([float(v['mean_energy']) for v in er]).reshape(15,64);record=next(v for v in rec if v['session']==sid)
   c=np.array([float(v['r']) for v in qr]);lo=np.array([float(v['r_CI95_low']) for v in qr]);hi=np.array([float(v['r_CI95_high']) for v in qr]);strength=np.array([float(v['mean_strength']) for v in qr]);sem=np.array([float(v['trial_sem_conditional_contacts']) for v in qr]);r=float(record['r_bbn_mean14']);clear=record['clear20pct']=='True';n=np.array([int(er[i*64]['n_trials']) for i in range(15)]);source=[epath,upath,'reports/reconstruction_v1/penetration_correlations.csv','reports/reconstruction_v1/group_statistics.json']
  else:
   er=[v for v in ue if v['session']==sid];qr=[v for v in ur if v['session']==sid and int(v['actual_stimulus_code'])<=14];e=np.array([float(v['energy']) for v in er]).reshape(15,23);record=next(v for v in us if v['session']==sid)
   c=np.array([float(v['r_BBN']) for v in qr]);lo=np.array([float(v['r_trial_CI95_low']) for v in qr]);hi=np.array([float(v['r_trial_CI95_high']) for v in qr]);strength=np.array([float(v['mean_energy']) for v in qr]);sem=np.array([float(v['trial_sem']) for v in qr]);r=record['r_BBN_mean14'];clear=record['clear20pct'];n=np.array([int(er[i*23]['n_trials']) for i in range(15)]);source=['reports/stimulus_sync_v1/relabel/frequency_energy.csv','reports/stimulus_sync_v1/relabel/frequency_correlations_magnitude.csv','reports/stimulus_sync_v1/relabel/penetration_summary.json','reports/alignment_impact_v1/group_summary.json']
  D[sid]={'probe':probe,'short_id':('D' if probe=='DiSc' else 'U')+str(idx+1),'energy':e,'r_tone':c,'ci_low':lo,'ci_high':hi,'strength':strength,'sem':sem,'r':r,'clear':clear,'n':n,'sources':source}

def axes(fig,rect):return fig.add_axes(rect)
def sub(rect,x,y,w,h):a,b,c,d=rect;return [a+x*c,b+y*d,w*c,h*d]
def title(fig,rect,lab,text):fig.text(rect[0],rect[1]+rect[3],lab+'  '+text,ha='left',va='bottom',fontsize=9,fontweight='bold')
def freqaxis(ax):
 ax.set_xlim(.5,14.5);ax.set_xticks(range(1,15));ax.set_xticklabels(FX,rotation=90);ax.set_xlabel('Tone frequency (kHz)')
def panelA(fig,rect):
 sid=S['examples']['DiSc'];d=D[sid];e=d['energy'].reshape(15,8,8).transpose(0,2,1);best=int(np.argsort(d['strength'],kind='stable')[-1]);vmin=float(e.min());vmax=float(e.max());title(fig,rect,'A','DiSc spatial maps')
 for k,(data,label) in enumerate([(e[best],FX[best]+' kHz'),(e[14],'BBN')]):
  ax=axes(fig,sub(rect,.08+.50*k,.36,.37,.46));im=ax.imshow(data,origin='upper',interpolation='nearest',aspect='auto',cmap='viridis',vmin=vmin,vmax=vmax);ax.set_xticks([0,7]);ax.set_yticks([0,7]);ax.set_title(label,pad=3);ax.set_xlabel('Direction index',labelpad=1)
  if not k:ax.set_ylabel('Depth index',labelpad=1)
  else:ax.tick_params(labelleft=False)
 cax=axes(fig,sub(rect,.12,.16,.80,.035));fig.colorbar(im,cax=cax,orientation='horizontal',ticks=np.linspace(vmin,vmax,3),format='%.2g',label='Δ mean |MUA| (source units)')
 fig.text(rect[0]+rect[2]/2,rect[1]+rect[3]*.90,sid,ha='center',fontsize=8)

def panelD(fig,rect):
 sid=S['examples']['UPROBE'];e=D[sid]['energy'];title(fig,rect,'D','UPROBE contact responses');ax=axes(fig,sub(rect,.11,.40,.86,.42));im=ax.imshow(e.T,origin='upper',interpolation='nearest',aspect='auto',cmap='viridis',vmin=float(e.min()),vmax=float(e.max()));ax.set_xticks(range(15));ax.set_xticklabels(FX+['BBN'],rotation=90);ax.set_yticks([0,11,22]);ax.set_ylabel('Contact index',labelpad=1);ax.set_xlabel('')
 cax=axes(fig,sub(rect,.15,.12,.78,.035));fig.colorbar(im,cax=cax,orientation='horizontal',ticks=np.linspace(float(e.min()),float(e.max()),3),format='%.2g',label='Δ mean |MUA| (stored counts)');fig.text(rect[0]+rect[2]/2,rect[1]+rect[3]*.90,sid+' (tones in kHz)',ha='center',fontsize=8)

def curves(fig,rect,probe,lab):
 d=D[S['examples'][probe]];title(fig,rect,lab,probe+' frequency responses');x=np.arange(1,15)
 a=axes(fig,sub(rect,.14,.62,.83,.29));a.plot(x,d['r_tone'],'o-',ms=2.8,color='black');a.fill_between(x,d['ci_low'],d['ci_high'],color='.78',alpha=.8);a.axhline(0,color='.6',ls=':',lw=.6);a.set(ylim=(-1.05,1.05),ylabel='BBN–tone r',xlim=(.5,14.5),yticks=[-1,0,1]);a.set_xticks(x);a.tick_params(labelbottom=False);a.text(.02,.04,'95% trial CI',transform=a.transAxes,fontsize=8)
 a=axes(fig,sub(rect,.14,.20,.83,.29));a.errorbar(x,d['strength'],yerr=d['sem'],fmt='o-',ms=2.8,color='black',ecolor='.35',capsize=1.5);a.axhline(0,color='.6',ls=':',lw=.6);a.set_ylabel('Magnitude\n'+('source units' if probe=='DiSc' else 'stored counts'),labelpad=2);freqaxis(a);a.text(.98,.94,'Mean ± trial SEM',ha='right',va='top',transform=a.transAxes,fontsize=8)

def group(fig,rect,probe,lab):
 title(fig,rect,lab,probe+' group');g=groups[probe];rs=[D[s] for s in S['sessions'][probe]];a=axes(fig,sub(rect,.14,.40,.83,.48));a.axhspan(*g['CI95'],color='.85');a.axhline(g['mean_r'],color='black',lw=.9)
 for i,d in enumerate(rs):a.plot(i+1,d['r'],'o',ms=4.5,mfc='black' if d['clear'] else 'white',mec='black',zorder=3)
 a.set(ylim=(0,1.04),yticks=[0,.5,1],xlim=(.5,len(rs)+.5),xticks=range(1,len(rs)+1),xticklabels=[d['short_id'] for d in rs],ylabel='BBN–mean-tone r',xlabel='Penetration')
 fig.text(rect[0]+.14*rect[2],rect[1]+.15*rect[3],'n = %d; mean r = %.3f\n95%% penetration CI [%.3f, %.3f]'%(g['n'],g['mean_r'],*g['CI95']),fontsize=8,va='center')
 fig.text(rect[0]+.14*rect[2],rect[1]+.015*rect[3],'Exact p = %.5g; filled: %d/%d clear'%(g['p_exact_two_sided'],sum(v['clear'] for v in rs),len(rs)),fontsize=8)

funcs={'A':panelA,'D':panelD,'B':lambda f,r:curves(f,r,'DiSc','B'),'E':lambda f,r:curves(f,r,'UPROBE','E'),'C':lambda f,r:group(f,r,'DiSc','C'),'F':lambda f,r:group(f,r,'UPROBE','F')}
def export_main():
 fig=plt.figure(figsize=(15/2.54,23/2.54));rects={'A':[.06,.72,.405,.23],'D':[.56,.72,.405,.23],'B':[.06,.36,.405,.29],'E':[.56,.36,.405,.29],'C':[.06,.055,.405,.23],'F':[.56,.055,.405,.23]}
 for lab,rect in rects.items():funcs[lab](fig,rect)
 fig.text(.5,.015,'Independent reconstruction • index coordinates • penetrations ≠ independent animals',ha='center',fontsize=8)
 paths=sorted(set(p for d in D.values() for p in d['sources']))
 save(fig,O,'fig5_candidate_v1',[R/p for p in paths],notes='Frozen A–F independent candidate; sources and example rule in frozen_specification.json',width=15)
 for lab,fn in funcs.items():
  fig=plt.figure(figsize=(15/2.54,11/2.54));fn(fig,[.08,.10,.85,.78]);save(fig,O/'panels','fig5_panel_'+lab,[R/p for p in paths],notes='Separate editable panel proof,15cm; main composite controls adopted display size',width=15)
 # Machine-readable exact figure binding includes every visible numerical source.
 arrays={}
 for sid,d in D.items():
  for k in ['energy','r_tone','ci_low','ci_high','strength','sem','n']:arrays[sid+'__'+k]=d[k]
 np.savez_compressed(str(O/'figure_data.npz'),**arrays)
 manifest={lab:{'purpose':S['panels'][lab],'sessions':[S['examples']['DiSc' if lab in 'AB' else 'UPROBE']] if lab in 'ABDE' else S['sessions']['DiSc' if lab=='C' else 'UPROBE'],'sources':{p:digest(R/p) for p in (D[S['examples']['DiSc' if lab in 'AB' else 'UPROBE']]['sources'] if lab in 'ABDE' else paths)},'data_archive':'figure_data.npz','transform':'exact array presentation; no smoothing or normalization','layout_fraction':rects[lab]} for lab in funcs}
 (O/'panel_source_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 with (O/'penetration_results.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['short_id','session','probe','contacts','trials','r_BBN_mean14','clear20pct','best_frequency_hz','runner_up_frequency_hz'])
  for sid,d in D.items():
   order=np.argsort(d['strength'],kind='stable');w.writerow([d['short_id'],sid,d['probe'],d['energy'].shape[1],int(d['n'].sum()),d['r'],d['clear'],FREQ[order[-1]],FREQ[order[-2]]])
 (O/'group_results.json').write_text(json.dumps({p:{k:g[k] for k in ['n','mean_r','CI95','p_exact_two_sided']} for p,g in groups.items()},indent=2)+'\n')

def supplements():
 out=O/'supplement';out.mkdir(exist_ok=True);manifest=[]
 def copy(src,dest,caption,status):
  src=R/src;dest=out/dest;shutil.copyfile(src,dest);manifest.append({'file':str(dest.relative_to(O)),'source':str(src.relative_to(R)),'sha256':digest(src),'caption':caption,'status':status})
 for i,sid in enumerate(S['sessions']['DiSc'],1):
  for stem in ['maps_1','maps_2']:
   for ext in ['pdf','png','qa.json']:
    p='reports/figure_qa_v2/fig5_D%d_%s.%s'%(i,stem,ext)
    copy(p,'S1_D%d_%s.%s'%(i,stem,ext),sid+': original validated15stimulus maps / fixed-depth directional analysis. Actual frequency dictionary now sequence-validated; original artwork says historical labels. No normalization; retain shared scale within penetration.','INHERITED_VALUES')
  siddata=D[sid]; energy=siddata['energy'].reshape(15,8,8).transpose(0,2,1)
  summary=next(v for v in json.loads((R/'reports/extensions_v1/disc_summary.json').read_text()) if v['session']==sid); depth=summary['fixed_depth_index']; dr=[v for v in rows('reports/extensions_v1/disc_directions.csv') if v['session']==sid]
  fig=plt.figure(figsize=(15/2.54,18/2.54)); axs=fig.subplots(3,1); fig.subplots_adjust(left=.16,right=.84,bottom=.16,top=.9,hspace=.7)
  im=axs[0].imshow(energy[:14,depth,:].T,aspect='auto',interpolation='nearest',cmap='viridis',extent=(.5,14.5,7.5,-.5));axs[0].set(ylabel='Direction index',yticks=range(8),title='Fixed depth index '+str(depth));fig.colorbar(im,ax=axs[0],label='Source units',fraction=.035,pad=.025)
  xx=np.arange(1,15);axs[1].plot(xx,[int(v['maximum_direction_index']) for v in dr],color='.6');sc=axs[1].scatter(xx,[int(v['maximum_direction_index']) for v in dr],c=[float(v['bootstrap_probability_same_max_direction']) for v in dr],vmin=0,vmax=1,cmap='viridis',s=22);axs[1].set(ylabel='Maximum direction',yticks=range(8),title='Trial-bootstrap support for observed maximum');fig.colorbar(sc,ax=axs[1],fraction=.035,pad=.025,label='Probability',ticks=[0,.5,1])
  axs[2].errorbar(xx,siddata['strength'],yerr=siddata['sem'],fmt='o-',color='black',ms=3,capsize=2);axs[2].axhline(0,color='.6',ls=':');axs[2].set(ylabel='Top 16 magnitude\n(source units)',title='Conditional mean ± trial SEM');freqaxis(axs[2])
  for ax in axs[:2]:ax.set(xlim=(.5,14.5),xticks=[1,4,7,10,14],xticklabels=['1','4','7','10','14']);ax.set_xlabel('Actual tone code (frequency key below)')
  fig.text(.16,.96,'D%d '%i+sid,fontsize=10);fig.text(.16,.035,'Depth selected once from mean tone response; index coordinates only.\nMagnitude uses strongest 16 contacts per tone; conditional uncertainty.',fontsize=8)
  name='S1_D%d_direction'%i;paths=['reports/energy_v1/'+sid+'_energy.csv','reports/extensions_v1/disc_directions.csv','reports/extensions_v1/'+sid+'_trial_uncertainty.csv'];save(fig,out,name,[R/p for p in paths],notes='Frozen values; fixes inherited all-contact magnitude label to top16; no recalculation')
  for ext in ['pdf','png','qa.json']:
   dest=out/(name+'.'+ext);manifest.append({'file':str(dest.relative_to(O)),'source':paths,'sha256':digest(dest),'caption':sid+': fixed-depth directions with trial-bootstrap support; top16-contact magnitude and conditional trial SEM. Actual frequency labels.','status':'CURRENT_PRESENTATION_FROZEN_VALUES'})
 for i,sid in enumerate(S['sessions']['UPROBE'],1):
  copy('reports/stimulus_sync_v1/figures/'+sid+'_frequency_review.png','S2_U%d_%s.png'%(i,sid),sid+': corrected identities; sd27005MUA-TTL correction only.180mm source,minimum8pt at180mm; do not shrink to150mm.','CURRENT_PRIMARY')
 for src,dest,cap in [('sd27005_two_corrections','S3_sd27005_two_corrections','Timing changes response values; identity conversion only permutes'),('sd27005_actual_frequency_waveforms','S3_sd27005_waveforms','MUA-trigger-relative waveforms; no acoustic latency'),('all_eight_frequency_order','S4_frequency_order','Incorrect order versus actual frequency; fixed-order history confound'),('remaining_seven_TTL','S6_remaining_TTL','Seven full MUA audits; bounded field checks'),('sd27005_threshold_diagnostic','S6_sd27005_threshold','Diagnostic200fullpass;500localonly; notadopted')]:
  copy('reports/stimulus_sync_v1/figures/'+src+'.png',dest+'.png',cap+'; retain180mm display width','CURRENT_EVIDENCE')
 for i in range(1,9):
  for ext in ['pdf','png']:
   copy('reports/figure_qa_v2/fig5_U%d_sensitivity.%s'%(i,ext),'S5_U%d_historical_masks.%s'%(i,ext),'Historical raw-code ordering and frozen exploratory masks; NOT current acoustic axes; U8 sd27005 is PRE-TIMING-CORRECTION. No mask is adopted.','HISTORICAL_SENSITIVITY_ONLY')
 for i in [4,5,6]:
  for ext in ['pdf','png']:
   copy('reports/figure_qa_v2/fig5_D%d_mds.%s'%(i,ext),'S7_D%d_MDS.%s'%(i,ext),'Frozen exploratory MDS; no tonotopy. D1–D3 remain ZERO_NORM_STOP.','EXPLORATORY')
 for ext in ['pdf','png']:
  copy('reports/figure_qa_v2/fig5_sd27005_ttl_windows.'+ext,'S6_sd27005_historical_artifact.'+ext,'Historical field artifact and ordinal mismatch; subsequent MUA correction documented separately.','HISTORICAL_FAILURE_EVIDENCE')
 (O/'supplement_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':
 for p,h in S['source_hashes'].items():assert digest(R/p)==h,p
 export_main();supplements();print('Main6panels and supplements assembled')
