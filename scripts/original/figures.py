"""Revised scientific Figure5 with original scores and newly calculated SEM."""
from run_analysis import *
import importlib.util
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text

assert (O/'UNCERTAINTY_COMPLETE.json').exists()
spec=importlib.util.spec_from_file_location('v4_layout_reference',R/'analysis/jne_publication/assemble.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42})
data=np.load(str(O/'figure_data.npz'),allow_pickle=False);pr=rows(O/'penetration_results.csv');unc=rows(O/'corrected_uncertainty.csv');masks=rows(O/'contact_masks.csv');g=json.loads((O/'group_results.json').read_text())
F=O/'figures';F.mkdir(exist_ok=True);qa=[]
old.S['examples']={'DiSc':'sd33_240110_115023','UPROBE':'sd21012'}
def save(fig,name):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();texts=[];clip=[];hidden=set()
    for ax in fig.axes:
        for axis in [ax.xaxis,ax.yaxis]:
            all_ticks={id(t) for tick in axis.get_major_ticks()+axis.get_minor_ticks() for t in [tick.label1,tick.label2]}
            drawn={id(t) for tick in axis._update_ticks() for t in [tick.label1,tick.label2]} if ax.axison else set();hidden.update(all_ticks-drawn)
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in hidden:continue
        b=t.get_window_extent(renderer)
        if not b.width or not b.height:continue
        texts.append({'text':t.get_text(),'pt':t.get_fontsize()})
        if b.x0 < -1 or b.y0 < -1 or b.x1>fig.bbox.width+1 or b.y1>fig.bbox.height+1:clip.append(t.get_text())
    record={'figure':name,'width_cm':fig.get_figwidth()*2.54,'minimum_font_pt':min(t['pt'] for t in texts),'clipped':clip,'source':'figure_data.npz; corrected_uncertainty.csv; group_results.json'};qa.append(record)
    assert record['minimum_font_pt']>=8 and not clip,record
    fig.savefig(str(F/(name+'.pdf')),facecolor='white');fig.savefig(str(F/(name+'.png')),dpi=300,facecolor='white');plt.close(fig)

def install(phase):
    for r in [r for r in pr if r['analysis']==phase]:
        sid=r['session'];d=old.D[sid];prefix=phase+'__'+sid+'__'
        d.update(energy=data[prefix+'energy'],strength=data[prefix+'tone_response_scores'],r_tone=data[prefix+'r_tone'],r=float(r['r']),clear=r['clear']=='True')
        if phase=='B_corrected':
            u=[v for v in unc if v['session']==sid];assert len(u)==14
            d.update(sem=np.array([float(v['conditional_trial_SEM']) for v in u]),ci_low=np.array([float(v['r_CI95_low']) for v in u]),ci_high=np.array([float(v['r_CI95_high']) for v in u]))
    old.groups=g[phase]

def group(fig,rect,probe,lab):
    old.title(fig,rect,lab,probe+' group');gg=old.groups[probe];rs=[old.D[s] for s in gg['sessions']]
    a=old.axes(fig,old.sub(rect,.14,.38,.83,.51));a.axhspan(*gg['CI95'],color='.88');a.axhline(gg['mean_r'],color='black',lw=1)
    for i,d in enumerate(rs):a.plot(i+1,d['r'],'o',ms=5.3,mfc='black' if d['clear'] else 'white',mec='black',mew=1.1,zorder=3)
    a.set(ylim=(0,1.04),yticks=[0,.5,1],xlim=(.5,len(rs)+.5),xticks=range(1,len(rs)+1),xticklabels=[d['short_id'] for d in rs],ylabel='BBN–mean-tone r')
    fig.text(rect[0]+.14*rect[2],rect[1]+.15*rect[3],'n = %d; mean r = %.3f\n95%% CI [%.3f, %.3f]; p = %.5g'%(gg['n'],gg['mean_r'],*gg['CI95'],gg['p_exact_two_sided']),fontsize=8,va='center')

for phase,name in [('B_corrected','Figure5_corrected_original_method'),('A_historical','Figure5_historical_numerical_reconstruction')]:
    install(phase);fig=plt.figure(figsize=(15/2.54,23/2.54));rects={'A':[.06,.73,.405,.23],'D':[.56,.73,.405,.23],'B':[.06,.37,.405,.29],'E':[.56,.37,.405,.29],'C':[.06,.08,.405,.22],'F':[.56,.08,.405,.22]}
    for lab,rect in rects.items():
        if lab in 'CF':group(fig,rect,'DiSc' if lab=='C' else 'UPROBE',lab)
        elif phase=='A_historical' and lab in 'BE':
            probe='DiSc' if lab=='B' else 'UPROBE';d=old.D[old.S['examples'][probe]];old.title(fig,rect,lab,probe+' frequency responses');x=np.arange(1,15)
            for k,(values,ylabel) in enumerate([(d['r_tone'],'BBN–tone r'),(d['strength'],'Magnitude\n'+('source units' if probe=='DiSc' else 'stored counts'))]):
                ax=old.axes(fig,old.sub(rect,.14,.62 if k==0 else .20,.83,.29));ax.plot(x,values,'o-',ms=2.8,color='black');ax.set_ylabel(ylabel)
                if k==0:ax.set(ylim=(-1.05,1.05),yticks=[-1,0,1]);ax.tick_params(labelbottom=False)
                else:old.freqaxis(ax)
        else:old.funcs[lab](fig,rect)
    for ax in fig.axes:
        for t in ax.texts:
            if t.get_text()=='Mean ± trial SEM':t.set_position((.98,1.05));t.set_va('bottom');t.set_text('Mean ± conditional SEM')
    handles=[Line2D([],[],marker='o',ls='',mfc='black',mec='black',label='Filled: clearly separated maximum'),Line2D([],[],marker='o',ls='',mfc='white',mec='black',label='Open: no clearly separated maximum')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.012),ncol=1,frameon=False,handletextpad=.5,labelspacing=.35)
    if phase=='A_historical':fig.text(.5,.989,'Historical calculation; UPROBE raw-code labels',ha='center',va='top',fontsize=8)
    save(fig,name)

install('B_corrected')
# Each supplement shows all corrected stimulus profiles, selected window, original/v4 magnitudes.
for sid in g['B_corrected']['UPROBE']['sessions']:
    d=old.D[sid];mask=json.loads(next(m['selected_indices0'] for m in masks if m['analysis']=='B_corrected' and m['session']==sid));histmask=json.loads(next(m['selected_indices0'] for m in masks if m['analysis']=='A_historical' and m['session']==sid))
    e=d['energy'];h=data['A_historical__'+sid+'__energy'];hr=h.copy()
    for raw,actual in MAP.items():hr[actual-1]=h[raw-1]
    fig=plt.figure(figsize=(15/2.54,22/2.54));gs=fig.add_gridspec(4,1,left=.17,right=.88,bottom=.08,top=.94,hspace=.73)
    a=fig.add_subplot(gs[0]);im=a.imshow(e.T,origin='upper',aspect='auto',interpolation='nearest',cmap='viridis');a.set(xticks=range(15),xticklabels=old.FX+['BBN'],ylabel='Contact index');a.tick_params(axis='x',rotation=90)
    a.axhline(min(mask)-.5,color='white',ls='--',lw=1);a.axhline(max(mask)+.5,color='white',ls='--',lw=1)
    cb=fig.add_axes([.91,.80,.017,.13]);fig.colorbar(im,cax=cb,label='MUA energy (counts)')
    b=fig.add_subplot(gs[1]);x=np.arange(23);b.plot(x,hr[:14].mean(0),'--',color='.5',label='Historical mean tone');b.plot(x,e[:14].mean(0),color='#0072B2',label='Corrected mean tone');b.axvspan(min(mask)-.5,max(mask)+.5,color='#0072B2',alpha=.12);b.set(xlabel='Contact index',ylabel='Mean-tone energy\n(counts)');b.legend(frameon=False,fontsize=8,ncol=1,loc='upper left')
    c=fig.add_subplot(gs[2]);xx=np.arange(14);c.plot(xx,d['r_tone'],'o-',color='black',ms=3);c.fill_between(xx,d['ci_low'],d['ci_high'],color='.85');c.set(ylim=(-1.05,1.05),ylabel='BBN–tone r',xticks=xx,xticklabels=old.FX);c.tick_params(axis='x',rotation=90)
    a4=fig.add_subplot(gs[3]);a4.errorbar(xx,d['strength'],yerr=d['sem'],fmt='o-',color='#0072B2',ms=3,capsize=2,label='Original region');a4.plot(xx,e[:14].mean(1),'s--',color='.5',ms=3,label='All 23 contacts');a4.set(xticks=xx,xticklabels=old.FX,ylabel='Magnitude (counts)',xlabel='Tone frequency (kHz)');a4.tick_params(axis='x',rotation=90);a4.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,1.42))
    for label,ax in zip('ABCD',[a,b,c,a4]):ax.text(-.20,1.04,label,transform=ax.transAxes,fontweight='bold',fontsize=10)
    fig.suptitle(d['short_id']+': '+sid,fontsize=10,y=.985);save(fig,'S_UPROBE_'+sid)

sid='sd27005';fig,axs=plt.subplots(2,2,figsize=(15/2.54,14/2.54));fig.subplots_adjust(left=.13,right=.97,bottom=.13,top=.91,wspace=.43,hspace=.75)
for phase,color,label in [('A_historical','.5','Historical'),('B_corrected','#0072B2','Corrected')]:
    e=data[phase+'__'+sid+'__energy'];v=data[phase+'__'+sid+'__tone_response_scores'];r=data[phase+'__'+sid+'__r_tone'];mask=json.loads(next(m['selected_indices0'] for m in masks if m['analysis']==phase and m['session']==sid));actual=e.copy();scores=v.copy();corr=r.copy()
    if phase=='A_historical':
        for raw,ac in MAP.items():actual[ac-1]=e[raw-1]
        for raw,ac in MAP.items():
            if raw<15:scores[ac-1]=v[raw-1];corr[ac-1]=r[raw-1]
    axs[0,0].plot(range(23),actual[:14].mean(0),color=color,label=label);axs[0,0].axvspan(min(mask),max(mask),color=color,alpha=.1)
    axs[0,1].plot(range(23),actual[14],color=color,label=label)
    axs[1,0].plot(np.arange(14),corr,'o-',color=color,ms=3,label=label);axs[1,1].plot(np.arange(14),scores,'o-',color=color,ms=3,label=label)
for ax in axs[0]:ax.set_xlabel('Contact index');ax.legend(frameon=False)
axs[0,0].set_ylabel('Mean-tone energy\n(counts)');axs[0,1].set_ylabel('BBN energy (counts)')
for ax in axs[1]:ax.set(xticks=range(14),xticklabels=old.FX,xlabel='Actual tone frequency (kHz)');ax.tick_params(axis='x',rotation=90)
axs[1,0].set(ylabel='BBN–tone r',ylim=(-1.05,1.05));axs[1,1].set_ylabel('Original-region\nstrength (counts)')
for label,ax in zip('ABCD',axs.flat):ax.text(-.22,1.06,label,transform=ax.transAxes,fontsize=10,weight='bold')
fig.suptitle('sd27005: event-timing correction',fontsize=10);save(fig,'S_sd27005_timing')
comparison=[r for r in rows(O/'classification_reconciliation.csv') if r['probe']=='UPROBE']
fig,ax=plt.subplots(figsize=(15/2.54,10/2.54));fig.subplots_adjust(left=.32,right=.96,bottom=.24,top=.90)
for i,row in enumerate(comparison):
    for j,col in enumerate(['A_historical_clear','B_corrected_clear','C_v4_clear']):
        ax.plot(j,i,'o',ms=9,mfc='black' if row[col]=='True' else 'white',mec='black')
ax.set(xticks=range(3),xticklabels=['A: historical\noriginal method','B: corrected\noriginal method','C: corrected\nv4 method'],yticks=range(8),yticklabels=[r['id']+': '+r['session'] for r in comparison],xlim=(-.5,2.5),ylim=(7.5,-.5))
ax.set_title('Clearly separated strongest-tone responses',fontsize=10,pad=12)
ax.grid(axis='y',color='.9');ax.set_axisbelow(True)
fig.text(.5,.055,'Filled: clear; open: ambiguous. A to B: timing; B to C: margin definition.',ha='center',fontsize=8)
save(fig,'S_classification_comparison')
qa_path=O/'figure_QA.json';qa_path.write_text(json.dumps(qa,indent=2)+'\n')
panels={label:{'data':'figure_data.npz','analysis':'B_corrected','sessions':[old.S['examples']['DiSc' if label in 'AB' else 'UPROBE']] if label in 'ABDE' else g['B_corrected']['DiSc' if label=='C' else 'UPROBE']['sessions'],'uncertainty_source':'corrected_uncertainty.csv' if label in 'BE' else 'group_results.json' if label in 'CF' else None,'source_functions':'source_evidence/a1_analysis.py; figure5 DiSc helpers; analyze_uprobe_noise_similarity_group.py','symbols':'penetration_results.csv clear field'} for label in 'ABCDEF'}
js('panel_source_manifest.json',{'panels':panels,'plot_layout_source':str(R/'analysis/jne_nki_v4/figure5_v4.py'),'layout_source_sha256':sha(R/'analysis/jne_nki_v4/figure5_v4.py'),'artist_helper_source_sha256':sha(R/'analysis/jne_publication/assemble.py'),'original_manuscript_modified':False,'output_hashes':{p.name:sha(p) for p in sorted(F.iterdir()) if p.is_file()}})
print('Rendered',len(qa),'figure pairs; text QA passed')
