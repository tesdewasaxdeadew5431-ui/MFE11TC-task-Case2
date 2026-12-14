                                                                           
"""Render the main three-panel results figure from verified summary data."""

import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

src = Path(__file__).with_name('summary.json')
d = json.loads(src.read_text(encoding='utf8'))
out = Path(os.environ['FIGURE_OUT'])
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
                     'font.size':8.4, 'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':0.6, 'xtick.major.width':0.55, 'ytick.major.width':0.55,
                     'svg.fonttype':'none', 'pdf.fonttype':42,'axes.axisbelow':True})
ink, blue, rust, grey = '#152E41','#146895','#A64012','#495B66'
fig = plt.figure(figsize=(7.05,4.64), facecolor='white')
a=fig.add_axes([.077,.615,.90,.304]); b=fig.add_axes([.086,.15,.398,.315]); c=fig.add_axes([.637,.15,.339,.315])
for ax,title in [(a,'(a)  Sample defect rate by file block'),(b,'(b)  Average precision on the last 20%'),(c,'(c)  Captures at equal review volume')]:
    ax.set_title(title,loc='left',fontsize=9.6,color=ink,weight='bold',pad=8)
    ax.tick_params(length=2.5,pad=3,colors=ink)
    ax.spines['left'].set_color(grey);ax.spines['bottom'].set_color(grey)
    ax.grid(axis='y' if ax!=c else 'x',lw=.45,color='#D9E0E4')
x=np.arange(1,11); y=np.array(d['rates'])*100
bars=a.bar(x,y,width=.64,color=[blue]*8+[rust]*2,edgecolor=ink,linewidth=.35)
for bar in bars[-2:]:bar.set_hatch('////')
a.axvline(8.5,ls='--',lw=.8,color=grey)
a.set(xlim=(.4,10.6),ylim=(0,103),xticks=x,yticks=[0,25,50,75,100]); a.yaxis.set_major_formatter(PercentFormatter(decimals=0))
for i,v in zip(x,y):a.text(i,v+2.2,f'{v:.1f}%',ha='center',va='bottom',color=ink)
a.text(.8,82,'Training segment',color=blue,weight='bold');a.text(8.25,82,'Holdout starts here  →',ha='right',color=rust)
# The dotted baseline is holdout prevalence, equivalent to random-ranking average precision.
base=d['pos']/d['n']; b.axhline(base,ls=':',lw=1.1,color=grey)
b.text(2.12,base-.015,f'Baseline {base:.3f}',ha='right',va='top',color=grey,fontsize=7.8)
for key,offset,color,marker,label,dy,va in [('logistic',-.055,blue,'o','Logistic',.013,'bottom'),('forest',.055,rust,'s','Forest',-.014,'top')]:
    v=d['ap'][key];b.plot(np.arange(3)+offset,v,ls='none',marker=marker,ms=5,markeredgewidth=.5,markeredgecolor=ink,color=color,label=label)
    for i,u in enumerate(v):
        low=(i==1 and key=='forest');b.text(i+offset,u+(.011 if low else dy),f'{u:.3f}',ha='center',va='bottom' if low else va,fontsize=7.6,color=color)
b.set(xticks=range(3),xticklabels=['All (22)','Counts (4)','Other (18)'],yticks=[.7,.8,.9,1.0],xlim=(-.42,2.42),ylim=(.61,1.04))
b.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.17),ncol=2,handlelength=1,fontsize=8)
counts=d['tp']; labels=['Joint rule','Logistic','Forest']; palette=[ink,blue,rust]
for i,(v,color) in enumerate(zip(counts,palette)):
    c.barh(2-i,v,.46,color=color,edgecolor=ink,lw=.4)
    c.text(v-8,2-i,f'{v}  ({v/d["pos"]:.1%})',ha='right',va='center',color='white',fontsize=8.4,weight='bold')
c.set(yticks=[2,1,0],yticklabels=labels,xlim=(0,d['pos']),xticks=[0,100,200,300,d['pos']],ylim=(-.54,2.54))
c.set_xlabel(f'{d["k"]} of {d["n"]} reviewed; {d["pos"]} defects',color=ink,labelpad=4)
fig.text(.077,.021,'File order is unrelated to production time. Panel (c): full-input models; percentages denote defect recall.',color=grey,fontsize=8)
fig.savefig(out,dpi=500);fig.savefig(out.with_suffix('.svg'));fig.savefig(out.with_suffix('.pdf'));plt.close(fig)
