"""Paper figures: convergence (Fig. 1) and mid-plane error maps (Fig. 3).
Usage (from the repo root): python benchmarks/make_paper_figures.py outputs paper_figures
Needs outputs/benchmarks/spatial_convergence.npz, outputs/v2_temporal_multimode/*.json and the
v3 PINN models in outputs/v3_pinn/ (soft seed 2 and hard seed 1 are the median-error seeds)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

OUT, FIG = sys.argv[1], sys.argv[2]
os.makedirs(FIG, exist_ok=True)
C = {'FTCS': '#257de0', 'ADI': '#f47230', 'ADI4': '#00b894', 'ADI222': '#8a5cd6', 'ref': '#666666'}
plt.rcParams.update({'pdf.fonttype': 42, 'mathtext.fontset': 'dejavuserif', 'font.size': 8, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'axes.edgecolor': '#666666',
                     'legend.frameon': False, 'savefig.bbox': 'tight'})

def slope_tri(ax, x0, y0, p, w=1.6, label=None):
    x1 = x0 * w; y1 = y0 * w**p
    ax.plot([x0, x1, x1], [y0, y0, y1], color=C['ref'], lw=0.8)
    ax.text(x1 * 1.05, np.sqrt(y0 * y1), label or str(p), fontsize=7, color=C['ref'], va='center')

# ---------------- Fig. 1: convergence ----------------
d = np.load(os.path.join(OUT, 'benchmarks', 'spatial_convergence.npz'))
tm = json.load(open(os.path.join(OUT, 'v2_temporal_multimode', 'temporal_multimode_summary.json')))
fig, (a, b) = plt.subplots(1, 2, figsize=(4.85, 3.1))
a.loglog(d['h'], d['ftcs_l2'], 'o-', color=C['FTCS'], ms=5, lw=1.5, label='FTCS ($\\Delta t$ = 0.001 s)')
a.loglog(d['h'], d['adi_l2'], 's--', color=C['ADI'], ms=5, lw=1.5, mfc='white', label='ADI ($\\Delta t$ = 0.05 s)')
a.loglog(d['h'], d['combined_ftcs_l2'], 'o:', color=C['FTCS'], ms=4, lw=1, alpha=0.7, label='FTCS, fixed $r$ = 0.15')
slope_tri(a, 0.04, 1.3e-4, 2)
a.set_xticks([0.03, 0.05, 0.1]); a.set_xticklabels(['0.03', '0.05', '0.1']); a.minorticks_off(); a.set_yticks([1e-4, 3e-4, 1e-3, 3e-3]); a.set_yticklabels(['$10^{-4}$', '$3\\times10^{-4}$', '$10^{-3}$', '$3\\times10^{-3}$'])
a.set_xlabel('Grid spacing $h$ (m)'); a.set_ylabel('Relative $L_2$ error'); a.set_title('(a) Spatial refinement', fontsize=8)
a.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=1)
b.loglog(d['ftcs_dt_list'], d['ftcs_temp_errs'], 'o-', color=C['FTCS'], ms=5, lw=1.5, label='FTCS, mode (1,1,1)')
b.loglog(d['adi_dt_list'], d['adi_temp_errs'], 's-', color=C['ADI'], ms=5, lw=1.5, label='ADI, mode (1,1,1)')
r = tm['isolated_222_mode']['results']
b.loglog([x['actual_dt'] for x in r], [x['err_temporal_l2'] for x in r], 'v-', color=C['ADI222'], ms=5, lw=1.5, label='ADI, mode (2,2,2)')
r = tm['original_4mode']['results']
b.loglog([x['actual_dt'] for x in r], [x['err_temporal_l2'] for x in r], 'D-', color=C['ADI4'], ms=4.5, lw=1.5, label='ADI, four modes')
slope_tri(b, 0.15, 1.2e-5, 1); slope_tri(b, 0.3, 4e-7, 2); slope_tri(b, 22, 3e-8, 3)
b.set_xlabel('Time step $\\Delta t$ (s)'); b.set_ylabel('Temporal error'); b.set_title('(b) Temporal refinement', fontsize=8)
b.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_convergence.pdf')); fig.savefig(os.path.join(FIG, 'fig_convergence.png'), dpi=200)

# ---------------- Fig. 3: error maps ----------------
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_pinn_v3 import PINN, MODES
from scipy.linalg import solve_banded
a_, tend, N = 1e-4, 500.0, 32
x = np.linspace(0, 1, N); h = x[1] - x[0]; X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
T0 = np.sin(np.pi*X)*np.sin(np.pi*Y)*np.sin(np.pi*Z); Te = np.exp(-3*a_*np.pi**2*tend) * T0
I = (slice(1, -1),) * 3
def lap(A, ax):
    o = np.zeros_like(A); s = [slice(1, -1)]*3; sp = list(s); sp[ax] = slice(2, None); sm = list(s); sm[ax] = slice(None, -2)
    o[I] = A[tuple(sp)] - 2*A[I] + A[tuple(sm)]; return o
dt = 0.15*h*h/a_; n = int(np.ceil(tend/dt)); r = a_*(tend/n)/h/h; T = T0.copy()
for _ in range(n): T = T + r*(lap(T, 0) + lap(T, 1) + lap(T, 2))
F = T
dt = 0.5*h*h/a_; n = int(np.ceil(tend/dt)); r = a_*(tend/n)/h/h; m = N-2
ab = np.zeros((3, m)); ab[0, 1:] = -r/2; ab[1] = 1 + r; ab[2, :-1] = -r/2
def sol(R, ax):
    Q = np.moveaxis(R[I], ax, 0); sh = Q.shape; S = solve_banded((1, 1), ab, Q.reshape(m, -1)).reshape(sh)
    o = np.zeros_like(R); o[I] = np.moveaxis(S, 0, ax); return o
T = T0.copy()
for _ in range(n):
    Lx, Ly, Lz = lap(T, 0), lap(T, 1), lap(T, 2)
    T = sol(sol(sol(T + 0.5*r*Lx + r*Ly + r*Lz, 0) - 0.5*r*Ly, 1) - 0.5*r*Lz, 2)
A = T
inp = torch.tensor(np.stack([X.ravel(), Y.ravel(), Z.ravel(), np.ones(N**3)], 1), dtype=torch.float32)
P = {}
for v, seed in [('soft', 2), ('hard', 1)]:
    mdl = PINN(v, MODES['single_mode']); mdl.load_state_dict(torch.load(os.path.join(OUT, 'v3_pinn', f'{v}_single_mode_seed{seed}.pt'))); mdl.eval()
    with torch.no_grad(): P[v] = mdl(inp).numpy().reshape(N, N, N).astype(float)
k = N // 2
panels = [('FTCS', F), ('ADI', A), ('PINN, soft', P['soft']), ('PINN, hard', P['hard'])]
fig, axs = plt.subplots(1, 4, figsize=(5.0, 1.95))
norm = LogNorm(1e-6, 3e-2)
for ax, (t, U) in zip(axs, panels):
    E = np.abs(U - Te)[:, :, k].T
    im = ax.imshow(np.maximum(E, 1e-6), origin='lower', extent=(0, 1, 0, 1), cmap='magma_r', norm=norm)
    ax.set_title(t, fontsize=8); ax.set_xticks([0, 1]); ax.set_xticklabels(['0', '1']); ax.set_yticks([0, 1]); ax.set_yticklabels(['0', '1']); ax.grid(False)
    ax.set_xlabel('$x$ (m)', fontsize=8, labelpad=-6)
    ax.text(0.5, -0.42, f'max {E.max():.0e} °C', transform=ax.transAxes, fontsize=7.5, color="#191919", ha='center', va='top',
            bbox=dict(fc='white', ec='none', alpha=0.8, pad=1))
axs[0].set_ylabel('$y$ (m)', fontsize=8)
for ax in axs[1:]: ax.set_yticklabels([])
cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02); cb.set_label('$|T - T_{\\mathrm{exact}}|$ (°C)', fontsize=8); cb.ax.tick_params(labelsize=9.5)
fig.savefig(os.path.join(FIG, 'fig_errormaps.pdf')); fig.savefig(os.path.join(FIG, 'fig_errormaps.png'), dpi=200)
print('figures written to', FIG)
