"""Re-time the canonical 32^3 FTCS and ADI solves (2 warm-ups + 10 timed runs) and record the machine.
Usage: python benchmarks/time_canonical.py outputs/v3_timing/canonical_timing.json"""
import contextlib, io, json, os, platform, sys, time
import numpy as np, scipy, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from solver_3d.ftcs_3d import solve_ftcs_3d
from solver_3d.adi_3d import solve_adi_3d

L, N, TEND, ALPHA = 1.0, 32, 500.0, 1e-4
bc = {k: 0.0 for k in ['x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max']}
x = np.linspace(0, L, N); X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
T0 = np.sin(np.pi*X)*np.sin(np.pi*Y)*np.sin(np.pi*Z)
Te = np.exp(-3*ALPHA*np.pi**2*TEND)*T0
I = (slice(1, -1),)*3
out = {}
for name, fn, r in [('FTCS', solve_ftcs_3d, 0.15), ('ADI', solve_adi_3d, 0.5)]:
    ts = []
    for k in range(12):
        with contextlib.redirect_stdout(io.StringIO()):
            t0 = time.perf_counter(); res = fn(L, N, N, N, TEND, ALPHA, r, T0.copy(), bc); dt = time.perf_counter() - t0
        if k >= 2: ts.append(dt)
    T = res['T_final']
    out[name] = {'steps': int(res['num_steps']), 'r': float(res['r']), 'mean_s': float(np.mean(ts)), 'sd_s': float(np.std(ts, ddof=1)),
                 'rel_l2_int_pct': float(100*np.linalg.norm((T-Te)[I])/np.linalg.norm(Te[I])), 'times_s': ts}
    print(name, out[name]['steps'], f"{out[name]['mean_s']*1e3:.1f} ms", f"{out[name]['rel_l2_int_pct']:.4f}%")
cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), platform.processor()) if os.path.exists('/proc/cpuinfo') else platform.processor()
out['environment'] = {'cpu': cpu, 'logical_cores': os.cpu_count(), 'os': platform.system() + ' ' + platform.release(),
                      'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                      'torch': torch.__version__, 'torch_threads': torch.get_num_threads()}
os.makedirs(os.path.dirname(sys.argv[1]) or '.', exist_ok=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
