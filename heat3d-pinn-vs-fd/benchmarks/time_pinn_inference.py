"""Re-time PINN inference for all saved v3 models on an idle machine (2 warm-ups, 50 timed reps, median).
Usage: python benchmarks/time_pinn_inference.py outputs/v3_pinn"""
import sys, os, json, time, glob
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_pinn_v3 import PINN, MODES
d = sys.argv[1]; N = 32
x = np.linspace(0, 1, N); X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
inp = torch.tensor(np.stack([X.ravel(), Y.ravel(), Z.ravel(), np.ones(N**3)], 1), dtype=torch.float32)
out = {}
for f in sorted(glob.glob(os.path.join(d, '*_seed*.pt'))):
    var, rest = os.path.basename(f).split('_', 1); bench = rest.rsplit('_seed', 1)[0]
    m = PINN(var, MODES[bench]); m.load_state_dict(torch.load(f)); m.eval()
    with torch.no_grad():
        for _ in range(2): m(inp)
        ts = []
        for _ in range(50):
            t0 = time.perf_counter(); m(inp); ts.append(time.perf_counter() - t0)
    out[os.path.basename(f)[:-3]] = 1e3 * float(np.median(ts))
    print(os.path.basename(f), round(out[os.path.basename(f)[:-3]], 2))
json.dump(out, open(os.path.join(d, 'inference_retimed_ms.json'), 'w'), indent=1)
