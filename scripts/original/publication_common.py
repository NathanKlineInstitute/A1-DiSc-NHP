"""Fixed physical size export and inspectable text/axes geometry."""
import json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib import font_manager
import numpy as np
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Liberation Sans','DejaVu Sans'],'font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'figure.titlesize':11,'pdf.use14corefonts':False,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
COLORS=['#9c2c00','#cc7722','#277f8e','#535353'];CONDITIONS=['Peak','Mid','Low','Off-best']
def figure(w=15,h=12,**kw):return plt.figure(figsize=(w/2.54,h/2.54),**kw)
def save(fig,out,name,sources,status='READY_FOR_AUTHOR_REVIEW',notes='',width=15):
 out=Path(out);out.mkdir(exist_ok=True,parents=True);fig.canvas.draw();renderer=fig.canvas.get_renderer();scale=width/(fig.get_figwidth()*2.54);texts=[];clips=[]
 all_ticks=set();drawn_ticks=set()
 for ax in fig.axes:
  for axis in [ax.xaxis,ax.yaxis]:
   for tick in axis.get_major_ticks()+axis.get_minor_ticks():all_ticks.update([id(tick.label1),id(tick.label2)])
   if ax.axison and axis.get_visible():
    for tick in axis._update_ticks():drawn_ticks.update([id(tick.label1),id(tick.label2)])
 for obj in fig.findobj(Text):
  if not obj.get_visible() or not obj.get_text().strip():continue
  if id(obj) in all_ticks and id(obj) not in drawn_ticks:continue
  bb=obj.get_window_extent(renderer);fs=obj.get_fontsize()*scale
  if bb.width<=0 or bb.height<=0:continue
  row={'text':obj.get_text(),'effective_pt':fs,'bbox_px':list(bb.bounds)};texts.append(row)
  if bb.x0 < -1 or bb.y0 < -1 or bb.x1>fig.bbox.width+1 or bb.y1>fig.bbox.height+1:clips.append(obj.get_text())
 assert texts and min(t['effective_pt'] for t in texts)>=7.999,(name,'font')
 assert not clips,(name,'clipped',clips)
 # No bbox_inches=tight: it would change the actual publication width.
 fig.savefig(str(out/(name+'.pdf')));fig.savefig(str(out/(name+'.png')),dpi=300)
 panels=[{'bounds_fraction':list(a.get_position().bounds),'width_cm':a.get_position().width*fig.get_figwidth()*2.54,'height_cm':a.get_position().height*fig.get_figheight()*2.54} for a in fig.axes]
 rec={'name':name,'version':'v2','width_cm':fig.get_figwidth()*2.54,'height_cm':fig.get_figheight()*2.54,'display_width_cm':width,'minimum_effective_font_pt':min(t['effective_pt'] for t in texts),'font':'Helvetica-compatible Liberation Sans, embedded TrueType PDF and same raster font','status':status,'notes':notes,'clipped_text':clips,'overlap_check':'visual review required; no blanket automatic nonoverlap inference','axes':panels,'text':texts,'sources':{str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources}}
 (out/(name+'.qa.json')).write_text(json.dumps(rec,indent=2)+'\n');plt.close(fig)
