                                                            
"""Render the capacity and average-precision comparison figure from verified panel data."""

import os
import json
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = Path(os.environ['FIGURE_OUT'])
data = json.loads(Path(__file__).with_name('panel.json').read_text(encoding='utf-8'))
ink, blue, orange, grey = '#142F3D', '#146895', '#A64012', '#47616E'
mpl.rcParams.update({'font.family':'serif', 'font.serif':['Times New Roman','DejaVu Serif'],
                     'font.size':8.5, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.spines.left':False, 'axes.linewidth':.6,'pdf.fonttype':42,
                     'svg.fonttype':'none','axes.axisbelow':True,'text.color':ink})
fig = plt.figure(figsize=(7.06, 3.05), facecolor='white')
a = fig.add_axes([.065,.265,.341,.508]); b = fig.add_axes([.66,.265,.315,.508])
fig.text(.03,.904,'(a)  Defects found: counter LR minus TFT-B',fontsize=9.6,weight='bold')
fig.text(.516,.904,'(b)  Increment in AP: full LR minus subset',fontsize=9.6,weight='bold')
for ax in [a,b]:
    ax.tick_params(length=0,pad=4,labelcolor=ink)
    ax.spines['bottom'].set_color(grey)
# Panel (a) compares true positives at identical review budgets.
gap=np.subtract(data['tp'][0], data['tp'][1]); x=np.arange(4)
a.axhline(0,lw=.8,color=ink);a.grid(axis='y',color='#D3DEE1',lw=.4)
for i,v in enumerate(gap):
    a.bar(i,v,width=.55,color=orange if v<0 else blue,edgecolor=ink,lw=.5,hatch='///' if v<0 else '')
    a.text(i,v+(.9 if v>=0 else -.9),f'{v:+d}' if v else '0',ha='center',va='bottom' if v>=0 else 'top',fontsize=9,weight='bold')
a.set(xlim=(-.55,3.55),ylim=(-10,17),xticks=x,xticklabels=[str(x) for x in data['k']],yticks=[-6,0,6,12]);a.set_xlabel('Products selected from the high-count block',labelpad=5)
b.axvline(0,color=grey,ls=':',lw=.8);b.grid(axis='x',color='#DAE0E2',lw=.5)
for i,vals in enumerate(data['deltas']):
    for j,v in enumerate(vals):
        yy=2-i+(.19 if j==0 else -.19)
        color=[blue,orange][j]
        b.plot(v,yy,marker=['o','s'][j],ms=4.8,mec=ink,mew=.45,color=color)
        b.text(v+.004 if v<-.03 else v-.004,yy,f'{v:+.4f}',ha='left' if v<-.03 else 'right',va='center',fontsize=8.1,color=color)
b.set(yticks=[2,1,0],yticklabels=['Other 18','Counters','Without CF2-B'],ylim=(-.53,2.55),xlim=(-.085,.018),xticks=[-.08,-.06,-.04,-.02,0]);b.set_xlabel('Difference in average precision',labelpad=5)
fig.text(.025,.042,'LR: logistic regression. Gains favour counter-only LR.',fontsize=8,color=grey)
for x,mark,c,t in [(.532,'o',blue,'All rows'),(.721,'s',orange,'Unique inputs per side')]:
    fig.add_artist(mpl.lines.Line2D([x],[.056],marker=mark,color=c,ms=4.5,transform=fig.transFigure))
    fig.text(x+.013,.042,t,fontsize=8,color=grey)
fig.savefig(out,dpi=500);fig.savefig(out.with_suffix('.pdf'));fig.savefig(out.with_suffix('.svg'));plt.close(fig)
