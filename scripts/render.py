"""Render Figure 5 with the preserved artist functions."""
import ast,json,types
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.text import Text
from reproduce import ROOT,ORIGINAL,FREQ,rows,extract,sha

def render(out):
    data=np.load(str(out/'figure_data.npz'),allow_pickle=False)
    pr=rows(out/'penetration_results.csv');unc=rows(out/'uncertainty.csv')
    g=json.loads((out/'group_results.json').read_text())['final']
    D={}
    for r in pr:
        sid=r['session'];prefix='final__'+sid+'__';u=[v for v in unc if v['session']==sid]
        D[sid]={'probe':r['probe'],'short_id':r['id'],'energy':data[prefix+'energy'],'r_tone':data[prefix+'r_tone'],'strength':data[prefix+'tone_response_scores'],'r':float(r['r']),'clear':r['clear']=='True','sem':np.array([float(v['conditional_trial_SEM']) for v in u]),'ci_low':np.array([float(v['r_CI95_low']) for v in u]),'ci_high':np.array([float(v['r_CI95_high']) for v in u])}
    S={'examples':{'DiSc':'sd33_240110_115023','UPROBE':'sd21012'}}
    helpers=extract(ORIGINAL/'assemble.py',['axes','sub','title','freqaxis','panelA','panelD','curves'],{'D':D,'S':S,'FX':[format(f/1000,'.5g') for f in FREQ]})
    old=types.SimpleNamespace(**helpers);old.groups=g
    old.funcs={'A':old.panelA,'D':old.panelD,'B':lambda f,r:old.curves(f,r,'DiSc','B'),'E':lambda f,r:old.curves(f,r,'UPROBE','E')}
    # Preserve the rcParams statement inherited through publication_common.py.
    style_tree=ast.parse((ORIGINAL/'publication_common.py').read_text())
    style=next(n for n in style_tree.body if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and ast.dump(n.value.func)==ast.dump(ast.parse('plt.rcParams.update',mode='eval').body))
    style_module=ast.parse('');style_module.body=[style]
    exec(compile(style_module,'original/publication_common.py:style','exec'),{'plt':plt})
    # Exact historical matplotlib settings from assemble followed by final figures.py.
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'lines.linewidth':.8,'pdf.fonttype':42})
    plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'pdf.fonttype':42})
    F=out/'figures';F.mkdir();qa=[]
    scope=extract(ORIGINAL/'figures.py',['save','group'],{'old':old,'plt':plt,'Text':Text,'F':F,'qa':qa})
    scope.update({'install':lambda phase:None,'Line2D':Line2D})
    # Execute only the corrected-main figure loop, with its body unchanged.
    tree=ast.parse((ORIGINAL/'figures.py').read_text())
    loop=next(n for n in tree.body if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple) and [x.id for x in n.target.elts]==['phase','name'])
    loop.iter=ast.parse("[('final','Figure5')]",mode='eval').body
    module=ast.parse('');module.body=[loop];ast.fix_missing_locations(module)
    exec(compile(module,'original/figures.py:corrected-main','exec'),scope)
    for record in qa: record['source']='figure_data.npz; uncertainty.csv; group_results.json'
    from PIL import Image
    new=np.asarray(Image.open(F/'Figure5.png'));ref=np.asarray(Image.open(ROOT/'figures/Figure5.png'))
    same_shape=new.shape==ref.shape
    return {'figure_QA':qa,'reference_PDF_sha256':sha(ROOT/'figures/Figure5.pdf'),'png_same_dimensions':same_shape,'png_pixel_exact':bool(same_shape and np.array_equal(new,ref)),'png_max_channel_difference':int(np.max(abs(new.astype(int)-ref.astype(int)))) if same_shape else None,'matplotlib':matplotlib.__version__,'freetype':matplotlib.ft2font.__freetype_version__,'freetype_build_type':getattr(matplotlib.ft2font,'__freetype_build_type__',None),'PDF_byte_equality_required':False,'note':'PDF metadata can differ; numerical agreement is verified separately.'}
