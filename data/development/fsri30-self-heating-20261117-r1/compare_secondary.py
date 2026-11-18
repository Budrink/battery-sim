"""Before/after in original physical time; no fitted time or temperature transforms."""
import json,os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR','/tmp/battery-sim-mpl-cache')
sys.path.insert(0,str(root.parents[2]/'scripts'))
from fsri30_data import load
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
exp,_=load()
fig,axes=plt.subplots(2,1,figsize=(12,9))
for ax,cell,tc,limits in zip(axes,['B10','B17'],['T5','T4'],[(1700,1900),(1900,2220)]):
    ax.plot(exp['time_s'],exp[tc+'_k']-273.15,color='black',lw=1.2,label='Experiment '+tc)
    for folder,label,color in [('trial-006-clock-contact-pulse','Previous006','#c16651'),
                                ('trial-012-front-refinement','Candidate012','#287e58')]:
        rows=json.loads((root/folder/'analysis-cache.json').read_text())['rows']
        ax.plot([r['time_s'] for r in rows],[r['shells_c'][cell+':case:+x'] for r in rows],
                color=color,lw=1.2,label=label+' '+cell+' shell +x')
    ax.set_xlim(*limits);ax.set_ylim(0,1100);ax.grid(alpha=.25);ax.legend(loc='upper left')
    ax.set_ylabel('Temperature, C');ax.set_xlabel('Original physical time, s')
axes[1].axhline(250,color='grey',ls=':',lw=.8)
axes[1].axhline(400,color='grey',ls=':',lw=.8)
fig.suptitle('First two events: timing candidate; thermocouple mapping remains uncertain')
fig.tight_layout();fig.savefig(root/'secondary-before-after.png',dpi=150);plt.close(fig)
