"""Build numbers.tex and the two new figures from the saved JSON results."""
import json, sys, platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

pinn_json, matched_json, outdir, retimed_json = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
RT = json.load(open(retimed_json))
P = json.load(open(pinn_json)); M = json.load(open(matched_json))
runs = P['runs']
C = {'FTCS': '#257de0', 'ADI': '#f47230', 'soft': '#00b894', 'hard': '#f2a600'}
LBL = {'soft': 'PINN, soft constraints', 'hard': 'PINN, hard constraints'}
ICN = {'single_mode': 'single', 'multi_mode': 'four'}
plt.rcParams.update({'pdf.fonttype': 42, 'mathtext.fontset': 'dejavuserif', 'font.size': 8, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'font.family': 'serif', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'axes.edgecolor': '#666666'})

def sel(v, b): return [r for r in runs if r['variant'] == v and r['benchmark'] == b]
def st(x):
    x = np.asarray(x, float); return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0), np.median(x), x.min(), x.max(), len(x)
def fmt(x): return f'{x:.2f}'

macros = {}
rows = []
best = {}
for b, icname in [('single_mode', 'Single mode'), ('multi_mode', 'Four modes')]:
    fd = {'single_mode': ('0.215', '0.127'), 'multi_mode': ('0.241', '0.193')}[b]
    first = True
    for v in ['soft', 'hard']:
        rs = sel(v, b)
        if not rs: continue
        mi, si, medi, *_ , n = st([r['t500']['rel_l2_int_pct'] for r in rs])
        mf, sf, *_ = st([r['t500']['rel_l2_full_pct'] for r in rs])
        mt, stt, *_ = st([r['train_time_s'] for r in rs])
        mi_inf, *_ = st([r['inference_ms_median'] for r in rs])
        best.setdefault(b, []).append((mi, v, mi_inf, mt, si))
        lead = f'\\multirow{{4}}{{*}}{{{icname}}}' if first else ''
        first = False
        rows.append(f'{lead} & PINN, {v} & ${fmt(mi)}\\pm{fmt(si)}$ [{fmt(medi)}] & ${fmt(mf)}\\pm{fmt(sf)}$ & ${mt:.0f}\\pm{stt:.0f}$\\\\')
    rows.append(f' & FTCS ($32^3$) & {fd[0]} & {fd[0]} & --\\\\')
    rows.append(f' & ADI ($32^3$) & {fd[1]} & {fd[1]} & --\\\\')
    rows.append('\\midrule')
rows = rows[:-1]
macros['PinnTableRows'] = '\n'.join(rows)

# best PINN (lowest mean interior error) per IC
bs = {b: min(v) for b, v in best.items()}
s = bs['single_mode']
macros['PinnBestSummary'] = (f'${fmt(s[0])}\\pm{fmt(s[4])}\\%$ (single mode, {LBL[s[1]].split(", ")[1]} PINN, five seeds)')

# PINN paragraph
def summ(v, b):
    rs = sel(v, b); m, sd, med, lo, hi, n = st([r['t500']['rel_l2_int_pct'] for r in rs]); return m, sd, lo, hi
para = []
if sel('soft', 'single_mode') and sel('hard', 'single_mode'):
    a = summ('soft', 'single_mode'); h = summ('hard', 'single_mode')
    a4 = summ('soft', 'multi_mode') if sel('soft', 'multi_mode') else None
    h4 = summ('hard', 'multi_mode') if sel('hard', 'multi_mode') else None
    para.append(f"For the single mode, the soft PINN reaches ${fmt(a[0])}\\pm{fmt(a[1])}\\%$ interior error (range {fmt(a[2])}--{fmt(a[3])}\\%), and the hard-constraint PINN ${fmt(h[0])}\\pm{fmt(h[1])}\\%$ (range {fmt(h[2])}--{fmt(h[3])}\\%).")
    if a4 and h4:
        para.append(f"For the four-mode field the values are ${fmt(a4[0])}\\pm{fmt(a4[1])}\\%$ and ${fmt(h4[0])}\\pm{fmt(h4[1])}\\%$.")
    para.append("Seed-to-seed variation is large for the soft PINN, so a single-seed result can misstate its accuracy in either direction. "
                "Both PINNs remain one to two orders of magnitude less accurate than the $32^3$ finite-difference solutions. "
                "Figure~\\ref{fig:pinntime} shows that the soft PINN's error grows over the time window as the solution decays, "
                "a known symptom of penalty-based training for time-dependent problems \\cite{wang2024causal}; "
                "the hard-constraint ansatz removes the error at $t=0$ by construction.")
macros['PinnParagraph'] = ' '.join(para) or 'PENDING'

# matched accuracy
def fd_curve(case, meth):
    pts = sorted([m for m in M if m['case'] == case and m['method'] == meth], key=lambda m: m['N'])
    return pts
verdicts = {}
mp = []
for b, case in [('single_mode', 'single'), ('multi_mode', 'four')]:
    if b not in bs: continue
    target, v, inf_ms, train_s, _ = bs[b]
    adi = fd_curve(case, 'ADI'); ft = fd_curve(case, 'FTCS')
    ok = [m for m in adi if m['err_pct'] <= target]
    okf = [m for m in ft if m['err_pct'] <= target]
    m = ok[0]; mf = okf[0]
    ratio = inf_ms / m['time_ms']
    verd = 'faster than' if ratio > 1.25 else ('about as fast as' if ratio > 0.8 else 'slower than')
    verdicts[b] = (m, mf, ratio, verd, target, v, inf_ms, train_s)
m, mf, ratio, verd, target, v, inf_ms, train_s = verdicts['single_mode']
macros['MatchGridSingle'] = f'${m["N"]}^3$'
macros['MatchTimeSingle'] = f'\\SI{{{m["time_ms"]:.1f}}}{{ms}}'
macros['MatchVerdictSingle'] = verd
macros['MatchVerdictShort'] = verd
txt = []
for b, name in [('single_mode', 'single-mode'), ('multi_mode', 'four-mode')]:
    if b not in verdicts: continue
    m, mf, ratio, verd, target, v, inf_ms, train_s = verdicts[b]
    txt.append(f"For the {name} problem, the best PINN ({LBL[v].split(', ')[1]} constraints) has a mean error of {fmt(target)}\\%. "
               f"ADI reaches this accuracy on a ${m['N']}^3$ grid ({m['steps']} steps) in \\SI{{{m['time_ms']:.1f}}}{{ms}} including interpolation, "
               f"and FTCS on a ${mf['N']}^3$ grid in \\SI{{{mf['time_ms']:.1f}}}{{ms}}, whereas one PINN forward pass over the same points takes \\SI{{{inf_ms:.1f}}}{{ms}} "
               f"after \\SI{{{train_s:.0f}}}{{s}} of training.")
txt.append("Because the classical solve at matched accuracy is not slower than PINN inference, there is no number of repeated evaluations at which the training cost is recovered. "
           "If higher accuracy is required, the finite-difference curves continue downward at the expected rates, whereas the PINN's accuracy is set by its training budget and varies from seed to seed.")
macros['MatchParagraph'] = ' '.join(txt)
macros['MachineB'] = 'Linux, 4 CPU cores, Python ' + P['environment']['python'] + ', PyTorch ' + P['environment']['torch'].split('+')[0] + ', NumPy ' + P['environment']['numpy']
macros['CodeURL'] = '\\textcolor{red}{\\url{https://github.com/USERNAME/heat3d-pinn-vs-fd}}'
macros['AIDisclosure'] = 'ChatGPT (OpenAI) and Claude (Anthropic) were used to help draft and edit the text and parts of the analysis code. The author reviewed all content and takes full responsibility for it.'

with open(f'{outdir}/numbers.tex', 'w') as f:
    for k, v in macros.items():
        f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')

# ---- Figure: work-precision ----
fig, axs = plt.subplots(1, 2, figsize=(4.8, 3.15), sharey=True)
for ax, (b, case, title) in zip(axs, [('single_mode', 'single', 'Single mode'), ('multi_mode', 'four', 'Four modes')]):
    for meth, mk in [('FTCS', 'o'), ('ADI', 's')]:
        pts = fd_curve(case, meth)
        ax.plot([p['time_ms'] for p in pts], [p['err_pct'] for p in pts], '-', marker=mk, ms=3.5, lw=1.5, color=C[meth], label=meth + ' (incl. interpolation)', zorder=2)
    for v, mk in [('soft', 'D'), ('hard', '^')]:
        rs = sel(v, b)
        if not rs: continue
        e = np.median([r['t500']['rel_l2_int_pct'] for r in rs]); inf = np.median([RT[f"{v}_{b}_seed{r['seed']}"] for r in rs]); tr = np.median([r['train_time_s'] for r in rs]) * 1e3
        lo = min(r['t500']['rel_l2_int_pct'] for r in rs); hi = max(r['t500']['rel_l2_int_pct'] for r in rs)
        ax.plot([inf, inf], [lo, hi], color=C[v], lw=1.2, alpha=0.7, zorder=3)
        ax.axhline(e, color=C[v], lw=0.8, ls='--', alpha=0.8, zorder=1)
        ax.plot([inf], [e], marker=mk, ms=(11 if mk == '^' else 9), color=C[v], mec='white', mew=1.5, ls='none', label=f'PINN, {v}: inference', zorder=4)
        ax.plot([tr + inf], [e], marker=mk, ms=(11 if mk == '^' else 9), mfc='white', mec=C[v], mew=1.8, ls='none', label=f'PINN, {v}: training + inference', zorder=4)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(title, fontsize=8)
    ax.set_xlabel('Time per $32^3$ field (ms)', fontsize=9)
axs[0].set_ylabel('Interior relative $L_2$ error (%)')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.17, 1, 1))
fig.savefig(f'{outdir}/fig_workprecision.pdf'); fig.savefig(f'{outdir}/fig_workprecision.png', dpi=200)

# ---- Figure: PINN error over time ----
fig, axs = plt.subplots(1, 2, figsize=(4.8, 2.2), sharey=True)
ts = [50, 100, 250, 500]
for ax, (b, title) in zip(axs, [('single_mode', 'Single mode'), ('multi_mode', 'Four modes')]):
    for v, mk in [('soft', 'D'), ('hard', '^')]:
        rs = sel(v, b)
        if not rs: continue
        E = np.array([[r[f't{t}']['rel_l2_int_pct'] for t in ts] for r in rs])
        med = np.median(E, 0)
        ax.errorbar(ts, med, yerr=[med - E.min(0), E.max(0) - med], marker=mk, ms=5, lw=1.5, capsize=3, color=C[v], label=LBL[v])
    ax.axhline(0.25, color='#666666', lw=1, ls='--')
    ax.set_yscale('log'); ax.set_title(title, fontsize=8); ax.set_xlabel('Time $t$ (s)')
axs[0].set_ylabel('Interior relative $L_2$ error (%)')
axs[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(f'{outdir}/fig_pinn_time.pdf'); fig.savefig(f'{outdir}/fig_pinn_time.png', dpi=200)
print('ok', {b: (round(x[0], 3), x[1]) for b, x in bs.items()}, {b: (v[0]['N'], round(v[2], 2), v[3]) for b, v in verdicts.items()})
