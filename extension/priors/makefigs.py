"""Compact figures for the 2-page section (priors.pdf, uplift.pdf). usage: python makefigs.py [OUTDIR]"""
import sys, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, matplotlib.pyplot as plt
import plot_priors as pp
from tohoku import paths, priors as tp
from tohoku.geo import shift
out = sys.argv[1] if len(sys.argv) > 1 else str(paths.PRIORS_FIGURES)
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "savefig.dpi": 300})
pub = pp.published_values()
 
fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.3), layout="constrained")
ax = axes[0, 0]
m, sd = tp.TOHOKU["log10_potency"]
x = np.linspace(m-3.5*sd, m+3.5*sd, 300); pdf = np.exp(-.5*((x-m)/sd)**2)/(sd*np.sqrt(2*np.pi))
ax.fill_between(x, pdf, color=pp.BLUE, alpha=.25, lw=0); ax.plot(x, pdf, color=pp.BLUE, lw=1.4)
pp.stacked_dots(ax, pub["potency"])
ax.set(title="Potency", xlabel=r"$\log_{10}(P/\mathrm{m}^3)$", ylabel="density", ylim=(0, None))
for ax, title, xl, key, sc in [(axes[0,1],"Length","$L$ [km]","length",1e-3),(axes[0,2],"Width","$W$ [km]","width",1e-3),
                               (axes[1,0],"Strike","$\\phi$ [deg]","strike",1.),(axes[1,1],"Dip","$\\delta$ [deg]","dip",1.),
                               (axes[1,2],"Rake","$\\lambda$ [deg]","rake",1.)]:
    lo, hi = (v*sc for v in tp.TOHOKU[key]); h = 1/(hi-lo)
    ax.fill_between([lo,hi],h,color=pp.BLUE,alpha=.25,lw=0); ax.plot([lo,lo,hi,hi],[0,h,h,0],color=pp.BLUE,lw=1.4)
    pp.stacked_dots(ax, pub[key])
    ax.set(title=title, xlabel=xl, ylim=(0, 1.35*h)); ax.set_yticks([])
    ax.margins(x=.08)
axes[1,1].set_ylim(0, 2.0/(14-9))
for k,(n,lo,hi) in enumerate(pub["variable_dip"]):
    y=.78+.1*k; axes[1,1].plot([lo,hi],[y,y],color=pp.ORANGE,lw=1.2,marker="|",ms=6,transform=axes[1,1].get_xaxis_transform())
axes[1,1].margins(x=.15)
from matplotlib.lines import Line2D
fig.legend([plt.Rectangle((0,0),1,1,color=pp.BLUE,alpha=.4), Line2D([],[],marker="o",ls="",color=pp.ORANGE)],
           ["prior","published values"], loc="outside upper center", ncols=2, frameon=False)
fig.savefig(os.path.join(out,"priors.pdf")); plt.close(fig)
 
S = pp.ensemble(500)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.5), layout="constrained", gridspec_kw=dict(width_ratios=[1.25, 1]))
dist = np.linspace(-120e3, 330e3, 451); az = tp.BASE["strike"]+90
lon, lat = shift(tp.TOP_LON, tp.TOP_LAT, az, dist)
uz = np.array([pp.uplift(lon, lat, c) for c in S]); lo, med, hi = np.percentile(uz, [2.5,50,97.5], axis=0); km = dist/1e3
a.axhline(0,color="#b0b0b0",lw=.8); a.fill_between(km,lo,hi,color=pp.BLUE,alpha=.25,lw=0,label="95% interval")
a.plot(km,med,color=pp.BLUE,lw=1.6,label="median");
a.set(xlabel="distance down dip from up-dip edge [km]", ylabel="$u_z$ [m]", xlim=(km[0],km[-1])); a.legend(frameon=False, loc="upper right")
g_lon, g_lat = np.meshgrid(np.arange(135,150.001,.05), np.arange(30,45.001,.05))
peak = np.array([pp.uplift(g_lon,g_lat,c).max() for c in S]); 
b.hist(peak,bins=np.arange(2,21,.75),density=True,histtype="stepfilled",color=pp.BLUE,alpha=.35,label="500 samples")
b.plot(pp.PUBLISHED_MAX_UZ,np.full(8,.05),"D",ms=5,color=pp.ORANGE,mec="white",mew=.5,transform=b.get_xaxis_transform(),label="8 published")
b.set(xlabel="maximum uplift [m]", ylabel="density"); b.legend(frameon=False)
fig.savefig(os.path.join(out,"uplift.pdf")); plt.close(fig)
print("peak median", np.median(peak))
 