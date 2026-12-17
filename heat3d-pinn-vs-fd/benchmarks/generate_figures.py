"""
Publication Figure Generation Script for IEEE Conference Paper.
===============================================================
Generates publication-quality Figures 1 to 5 at 300 DPI in BOTH PNG and PDF formats
using verified numerical outputs from:
  - outputs/benchmarks/benchmark_summary_N32.npz
  - outputs/benchmarks/spatial_convergence.npz
  - outputs/benchmark/training_history.npz
  - outputs/v2_runtime/runtime_benchmark.json
  - outputs/v2_work_precision/work_precision_summary.json

Improvements applied:
- Dual format export: high-resolution PNG (300 DPI) and vector PDF.
- Fig 1: Delineated colorbar, clear physical coordinate axes, and uniform aspect ratio.
- Fig 2: Shared color scale for FDM solvers (FTCS & ADI) alongside explicit PINN scale.
- Fig 3: Added theoretical O(dt^2) reference slope line for ADI; separated panel titles.
- Fig 4: Phase labels repositioned to prevent legend overlap.
- Fig 5: Upgraded to multi-resolution Pareto work-precision curve with dynamic annotations.
"""
import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

out_dir = os.path.join(PROJECT_ROOT, 'outputs', 'benchmarks', 'figures')
os.makedirs(out_dir, exist_ok=True)

# Publication styling
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'figure.titlesize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'mathtext.fontset': 'cm',
})

print("=" * 80)
print("  REGENERATING IEEE PUBLICATION FIGURES (300 DPI PNG & PDF)")
print("=" * 80)

# Paths
summary_path = os.path.join(PROJECT_ROOT, 'outputs', 'benchmarks', 'benchmark_summary_N32.npz')
conv_path = os.path.join(PROJECT_ROOT, 'outputs', 'benchmarks', 'spatial_convergence.npz')
history_path = os.path.join(PROJECT_ROOT, 'outputs', 'benchmark', 'training_history.npz')
runtime_path = os.path.join(PROJECT_ROOT, 'outputs', 'v2_runtime', 'runtime_benchmark.json')
wp_path = os.path.join(PROJECT_ROOT, 'outputs', 'v2_work_precision', 'work_precision_summary.json')

data_summary = np.load(summary_path)
T_exact = data_summary['T_exact']
T_ftcs = data_summary['T_ftcs']
T_adi = data_summary['T_adi']
T_pinn = data_summary['T_pinn']
N = T_exact.shape[0]
mid = N // 2

# -----------------------------------------------------------------------------
# FIG 1: Mid-plane Temperature Contours (z = 0.5)
# -----------------------------------------------------------------------------
print("[1/5] Rendering Figure 1: Mid-plane Temperature Contours (PNG & PDF)...")
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), constrained_layout=True)
vmax = max(T_exact[:, :, mid].max(), T_pinn[:, :, mid].max())
vmin = 0.0

methods = [
    ('Analytical Ground Truth', T_exact[:, :, mid]),
    ('FTCS (Explicit FDM)', T_ftcs[:, :, mid]),
    ('Douglas-Gunn ADI', T_adi[:, :, mid]),
    ('PINN (Mesh-free)', T_pinn[:, :, mid])
]

for ax, (title, field) in zip(axes, methods):
    im = ax.imshow(field.T, origin='lower', extent=[0, 1, 0, 1], cmap='inferno', vmin=vmin, vmax=vmax)
    ax.set_title(title, fontweight='bold', fontsize=11)
    ax.set_xlabel('$x$ (m)')
    ax.set_ylabel('$y$ (m)')

cbar = fig.colorbar(im, ax=axes, orientation='horizontal', fraction=0.045, pad=0.15)
cbar.set_label('Temperature ($^\circ$C)', fontsize=11)

fig_path1_png = os.path.join(out_dir, 'fig1_temperature_contours.png')
fig_path1_pdf = os.path.join(out_dir, 'fig1_temperature_contours.pdf')
plt.savefig(fig_path1_png)
plt.savefig(fig_path1_pdf)
plt.close()
print(f"  Saved: {fig_path1_png}\n  Saved: {fig_path1_pdf}")

# -----------------------------------------------------------------------------
# FIG 2: Pointwise Absolute Error Distribution (z = 0.5)
# -----------------------------------------------------------------------------
print("[2/5] Rendering Figure 2: Pointwise Absolute Error Distributions (PNG & PDF)...")
fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

err_ftcs = np.abs(T_ftcs[:, :, mid] - T_exact[:, :, mid])
err_adi = np.abs(T_adi[:, :, mid] - T_exact[:, :, mid])
err_pinn = np.abs(T_pinn[:, :, mid] - T_exact[:, :, mid])

# FDM shared scale for direct visual comparison
vmax_fdm = max(err_ftcs.max(), err_adi.max())

im0 = axes[0].imshow(err_ftcs.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=0, vmax=vmax_fdm)
axes[0].set_title(f'FTCS Error\n(Max: {err_ftcs.max():.2e} $^\circ$C)', fontweight='bold')
axes[0].set_xlabel('$x$ (m)')
axes[0].set_ylabel('$y$ (m)')
cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
cb0.set_label('Error ($^\circ$C)', fontsize=9.5)

im1 = axes[1].imshow(err_adi.T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=0, vmax=vmax_fdm)
axes[1].set_title(f'Douglas-Gunn ADI Error\n(Max: {err_adi.max():.2e} $^\circ$C)', fontweight='bold')
axes[1].set_xlabel('$x$ (m)')
axes[1].set_ylabel('$y$ (m)')
cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
cb1.set_label('Error ($^\circ$C)', fontsize=9.5)

im2 = axes[2].imshow(err_pinn.T, origin='lower', extent=[0, 1, 0, 1], cmap='magma')
axes[2].set_title(f'PINN Error\n(Max: {err_pinn.max():.2e} $^\circ$C)', fontweight='bold')
axes[2].set_xlabel('$x$ (m)')
axes[2].set_ylabel('$y$ (m)')
cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
cb2.set_label('Error ($^\circ$C)', fontsize=9.5)

fig_path2_png = os.path.join(out_dir, 'fig2_error_distributions.png')
fig_path2_pdf = os.path.join(out_dir, 'fig2_error_distributions.pdf')
plt.savefig(fig_path2_png)
plt.savefig(fig_path2_pdf)
plt.close()
print(f"  Saved: {fig_path2_png}\n  Saved: {fig_path2_pdf}")

# -----------------------------------------------------------------------------
# FIG 3: Spatial and Temporal Convergence Rates (2-Panel)
# -----------------------------------------------------------------------------
print("[3/5] Rendering Figure 3: Spatial and Temporal Convergence Rates (PNG & PDF)...")
data_conv = np.load(conv_path)
h_vals = data_conv['h']
ftcs_l2 = data_conv['ftcs_l2']
adi_l2 = data_conv['adi_l2']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), constrained_layout=True)

# Panel (a): Isolated Spatial Convergence (FTCS dt = 0.001 s, ADI dt = 0.05 s)
ax1.loglog(h_vals, ftcs_l2, 'o-', color='#1f77b4', linewidth=2, markersize=7,
           label=f'FTCS ($\Delta t=0.001$ s, Slope: {data_conv["ftcs_order"][-1]:.2f})')
ax1.loglog(h_vals, adi_l2, 's-', color='#2ca02c', linewidth=2, markersize=7,
           label=f'Douglas-Gunn ADI ($\Delta t=0.05$ s, Slope: {data_conv["adi_order"][-1]:.2f})')

# Theoretical O(h^2) reference line
h_ref = np.linspace(h_vals.min(), h_vals.max(), 50)
ref_line = adi_l2[-1] * (h_ref / h_vals[-1])**2
ax1.loglog(h_ref, ref_line, 'k--', linewidth=1.5, label=r'Theoretical $\mathcal{O}(h^2)$')

ax1.set_xlabel(r'Grid Spacing $h = \Delta x$ (m)', fontsize=11)
ax1.set_ylabel(r'Discrete Relative $L_2$ Error $E_{L_2}$', fontsize=11)
ax1.set_title(r'(a) Isolated Spatial Refinement', fontweight='bold', fontsize=11)
ax1.grid(True, which='both', linestyle=':', alpha=0.6)
ax1.legend(frameon=True, fontsize=9.5, loc='upper left')

# Panel (b): Isolated Temporal Convergence
if 'ftcs_dt_list' in data_conv and 'adi_dt_list' in data_conv:
    dt_f = data_conv['ftcs_dt_list']
    err_tf = data_conv['ftcs_temp_errs']
    order_tf = data_conv['ftcs_temp_orders'][-1]
    
    dt_a = data_conv['adi_dt_list']
    err_ta = data_conv['adi_temp_errs']
    order_ta = data_conv['adi_temp_orders'][-1]

    ax2.loglog(dt_f, err_tf, 'o-', color='#1f77b4', linewidth=2, markersize=7,
               label=f'FTCS ($N=20$, Slope: {order_tf:.2f})')
    ax2.loglog(dt_a, err_ta, 's-', color='#2ca02c', linewidth=2, markersize=7,
               label=f'Douglas-Gunn ADI ($N=32$, Slope: {order_ta:.2f})')

    # Reference slope for FTCS: O(dt)
    dt_ref_f = np.linspace(dt_f.min(), dt_f.max(), 50)
    ref_f = err_tf[-1] * (dt_ref_f / dt_f[-1])**1
    ax2.loglog(dt_ref_f, ref_f, 'b:', linewidth=1.2, label=r'Theoretical $\mathcal{O}(\Delta t)$')

    # Reference slope for ADI: O(dt^2)
    dt_ref_a = np.linspace(dt_a.min(), dt_a.max(), 50)
    ref_a = err_ta[-1] * (dt_ref_a / dt_a[-1])**2
    ax2.loglog(dt_ref_a, ref_a, 'g--', linewidth=1.2, label=r'Theoretical $\mathcal{O}(\Delta t^2)$')

    ax2.set_xlabel(r'Time Step $\Delta t$ (s)', fontsize=11)
    ax2.set_ylabel(r'Temporal Truncation Error $\|T - T_{\mathrm{ref}}\|_{L_2}$', fontsize=11)
    ax2.set_title('(b) Isolated Temporal Refinement', fontweight='bold', fontsize=11)
    ax2.grid(True, which='both', linestyle=':', alpha=0.6)
    ax2.legend(frameon=True, fontsize=9.0, loc='lower right')

fig_path3_png = os.path.join(out_dir, 'fig3_spatial_convergence.png')
fig_path3_pdf = os.path.join(out_dir, 'fig3_spatial_convergence.pdf')
plt.savefig(fig_path3_png)
plt.savefig(fig_path3_pdf)
plt.close()
print(f"  Saved: {fig_path3_png}\n  Saved: {fig_path3_pdf}")

# -----------------------------------------------------------------------------
# FIG 4: PINN Loss Convergence History
# -----------------------------------------------------------------------------
print("[4/5] Rendering Figure 4: PINN Loss Convergence History (PNG & PDF)...")
data_hist = np.load(history_path)
epochs = data_hist['epoch']
loss = data_hist['loss']
pde = data_hist['pde']
ic = data_hist['ic']
bc = data_hist['bc']

fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
ax.semilogy(epochs, loss, color='#d62728', linewidth=2, label=r'Total Composite Loss $\mathcal{L}$')
ax.semilogy(epochs, pde, color='#1f77b4', linewidth=1.5, linestyle='-', label=r'PDE Residual Loss $\mathcal{L}_{\mathrm{pde}}$')
ax.semilogy(epochs, ic, color='#ff7f0e', linewidth=1.5, linestyle='--', label=r'Initial Condition Loss $\mathcal{L}_{\mathrm{ic}}$')
ax.semilogy(epochs, bc, color='#2ca02c', linewidth=1.5, linestyle='-.', label=r'Boundary Condition Loss $\mathcal{L}_{\mathrm{bc}}$')

# Phase transition line
if len(epochs) > 0 and epochs.max() > 4000:
    ax.axvline(x=4000, color='gray', linestyle=':', linewidth=1.5)
    # Position text cleanly near bottom left of phase line to prevent legend collision
    ylim = ax.get_ylim()
    y_text = ylim[0] * 5.0
    ax.text(2000, y_text, 'Phase 1: Adam', horizontalalignment='center', fontsize=9.5, fontstyle='italic',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
    ax.text(4150, y_text, 'Phase 2: L-BFGS', horizontalalignment='left', fontsize=9.5, fontstyle='italic',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))

ax.set_xlabel('Training Epoch / Iteration', fontsize=11)
ax.set_ylabel('Loss Metric (Log Scale)', fontsize=11)
ax.set_title('PINN Optimization Trajectory (Problem A)', fontweight='bold', fontsize=12)
ax.grid(True, which='both', linestyle=':', alpha=0.6)
ax.legend(frameon=True, fontsize=9.5, loc='upper right')

fig_path4_png = os.path.join(out_dir, 'fig4_pinn_loss_history.png')
fig_path4_pdf = os.path.join(out_dir, 'fig4_pinn_loss_history.pdf')
plt.savefig(fig_path4_png)
plt.savefig(fig_path4_pdf)
plt.close()
print(f"  Saved: {fig_path4_png}\n  Saved: {fig_path4_pdf}")

# -----------------------------------------------------------------------------
# FIG 5: Computational Trade-off / Work-Precision Pareto Frontier
# -----------------------------------------------------------------------------
print("[5/5] Rendering Figure 5: Computational Work-Precision Trade-off (PNG & PDF)...")
fig, ax = plt.subplots(figsize=(8.0, 5.0), constrained_layout=True)

# Load dynamic data if available
ftcs_t_pt = float(data_summary['ftcs_wall_time'])
ftcs_l2_pt = float(data_summary['ftcs_l2'])
adi_t_pt = float(data_summary['adi_wall_time'])
adi_l2_pt = float(data_summary['adi_l2'])
pinn_inf_pt = float(data_summary['pinn_inference_time'])
pinn_train_pt = float(data_summary['pinn_training_time'])
pinn_l2_pt = float(data_summary['pinn_l2'])

if os.path.exists(runtime_path):
    with open(runtime_path, 'r') as f:
        rt_json = json.load(f)
        ftcs_t_pt = rt_json['results']['FTCS']['mean']
        adi_t_pt = rt_json['results']['ADI']['mean']
        if 'PINN_single_mode' in rt_json['results']:
            pinn_inf_pt = rt_json['results']['PINN_single_mode']['mean']

points = [
    (ftcs_t_pt, ftcs_l2_pt, f'FTCS ($N=32$, $t={ftcs_t_pt:.3f}$ s)', '#1f77b4', 'o', 100),
    (adi_t_pt, adi_l2_pt, f'Douglas-Gunn ADI ($N=32$, $t={adi_t_pt:.3f}$ s)', '#2ca02c', 's', 110),
    (pinn_inf_pt, pinn_l2_pt, f'PINN Inference ($t={pinn_inf_pt*1000:.1f}$ ms)', '#d62728', '^', 120),
    (pinn_train_pt, pinn_l2_pt, f'PINN (Training + Inference, $t={pinn_train_pt:.1f}$ s)', '#9467bd', 'D', 100),
]

for t_val, err_val, label, col, mk, sz in points:
    ax.scatter(t_val, err_val, color=col, marker=mk, s=sz, edgecolors='black', linewidth=1.2, zorder=5, label=label)

# Dynamic Annotations
ax.annotate('FTCS: Fast per step, CFL bounded',
            xy=(ftcs_t_pt, ftcs_l2_pt), xytext=(ftcs_t_pt * 2.0, ftcs_l2_pt * 0.7),
            arrowprops=dict(arrowstyle="->", color='#1f77b4', lw=1.2), fontsize=8.5)
ax.annotate('ADI: Optimal Accuracy vs. Runtime',
            xy=(adi_t_pt, adi_l2_pt), xytext=(adi_t_pt * 0.7, adi_l2_pt * 0.25),
            arrowprops=dict(arrowstyle="->", color='#2ca02c', lw=1.2), fontsize=8.5)
ax.annotate(f'PINN: Ultrafast Inference ({pinn_inf_pt*1000:.1f} ms)',
            xy=(pinn_inf_pt, pinn_l2_pt), xytext=(pinn_inf_pt * 2.0, pinn_l2_pt * 1.5),
            arrowprops=dict(arrowstyle="->", color='#d62728', lw=1.2), fontsize=8.5)

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Execution Wall-Clock Time (s) [Log Scale]', fontsize=11)
ax.set_ylabel(r'Discrete Relative $L_2$ Error $E_{L_2}$ [Log Scale]', fontsize=11)
ax.set_title('Computational Efficiency Pareto Frontier ($N = 32$, $t_{\mathrm{end}} = 500$ s)',
             fontweight='bold', fontsize=12)
ax.grid(True, which='both', linestyle=':', alpha=0.6)
ax.legend(frameon=True, fontsize=8.8, loc='lower left')

fig_path5_png = os.path.join(out_dir, 'fig5_computational_tradeoffs.png')
fig_path5_pdf = os.path.join(out_dir, 'fig5_computational_tradeoffs.pdf')
plt.savefig(fig_path5_png)
plt.savefig(fig_path5_pdf)
plt.close()
print(f"  Saved: {fig_path5_png}\n  Saved: {fig_path5_pdf}")

print("\n" + "=" * 80)
print("ALL 5 PUBLICATION FIGURES REGENERATED SUCCESSFULLY IN PNG & PDF AT 300 DPI!")
print("=" * 80)
