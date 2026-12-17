"""
PINN v3 benchmark: soft-constraint baseline vs. hard-constraint PINN, multi-seed.

Fixes over the v2 multi-seed study:
  * every seed (including 42) is trained from scratch with the SAME optimizer schedule;
  * Latin-hypercube collocation sampling is seeded, so a seed fully determines a run;
  * statistics use the sample standard deviation (ddof=1);
  * errors are reported at t = 50, 100, 250, 500 s, not only at the final time.

Variants
  soft : original formulation, T = N(x,t~), loss = PDE + 10 IC + 10 BC
  hard : T = T0(x) + t~ * B(x) * N(x,t~),  B = 64 x(1-x) y(1-y) z(1-z)
         (IC and zero Dirichlet BC satisfied exactly; loss = PDE residual only)

Usage (from the project root):
  python benchmarks/run_pinn_v3.py                       # full study, 5 seeds
  python benchmarks/run_pinn_v3.py --seeds 0 --adam 200 --lbfgs 20 --out outputs/v3_smoke
"""
import argparse, json, os, platform, time
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import qmc

L, T_END, ALPHA = 1.0, 500.0, 1.0e-4
GAMMA = ALPHA * T_END / L**2          # 0.05
MODES = {
    'single_mode': [((1, 1, 1), 1.0)],
    'multi_mode': [((1, 1, 1), 1.0), ((2, 1, 1), 0.5), ((1, 2, 1), 0.5), ((1, 1, 2), 0.5)],
}


def field_np(X, Y, Z, t, modes):
    return sum(A * np.exp(-ALPHA * np.pi**2 * (i*i + j*j + k*k) * t)
               * np.sin(i*np.pi*X) * np.sin(j*np.pi*Y) * np.sin(k*np.pi*Z) for (i, j, k), A in modes)


def ic_torch(x, modes):
    return sum(A * torch.sin(i*np.pi*x[:, 0:1]) * torch.sin(j*np.pi*x[:, 1:2]) * torch.sin(k*np.pi*x[:, 2:3])
               for (i, j, k), A in modes)


class MLP(nn.Module):
    def __init__(self, layers=4, width=64):
        super().__init__()
        mods, d = [], 4
        for _ in range(layers):
            mods += [nn.Linear(d, width), nn.Tanh()]; d = width
        mods.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*mods)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


class PINN(nn.Module):
    def __init__(self, variant, modes):
        super().__init__()
        self.variant, self.modes, self.mlp = variant, modes, MLP()

    def forward(self, x):                      # x = (x, y, z, t~)
        n = self.mlp(x)
        if self.variant == 'soft':
            return n
        s = x[:, :3]
        B = 64.0 * torch.prod(s * (1.0 - s), dim=1, keepdim=True)
        return ic_torch(x, self.modes) + x[:, 3:4] * B * n


class Sampler:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def _lhs(self, d, n):
        return qmc.LatinHypercube(d=d, seed=self.rng).random(n)

    def interior(self, n):
        return torch.tensor(self._lhs(4, n), dtype=torch.float32, requires_grad=True)

    def boundary(self, n_face):
        out = []
        for dim in range(3):
            for val in (0.0, L):
                p = self._lhs(3, n_face)
                q = np.insert(p, dim, val, axis=1)
                out.append(torch.tensor(q, dtype=torch.float32))
        return torch.cat(out)

    def initial(self, n):
        p = self._lhs(3, n)
        return torch.tensor(np.hstack([p, np.zeros((n, 1))]), dtype=torch.float32)


def pde_residual(model, x):
    T = model(x)
    g = torch.autograd.grad(T, x, torch.ones_like(T), create_graph=True)[0]
    lap = 0.0
    for d in range(3):
        lap = lap + torch.autograd.grad(g[:, d:d+1], x, torch.ones_like(T), create_graph=True)[0][:, d:d+1]
    return g[:, 3:4] - GAMMA * lap


def losses(model, pts, modes):
    lp = torch.mean(pde_residual(model, pts['int'])**2)
    if model.variant == 'hard':
        z = torch.zeros((), dtype=lp.dtype)
        return lp, lp, z, z
    li = torch.mean((model(pts['ic']) - ic_torch(pts['ic'], modes))**2)
    lb = torch.mean(model(pts['bc'])**2)
    return lp + 10.0 * li + 10.0 * lb, lp, li, lb


def evaluate(model, modes, N=32):
    x = np.linspace(0, L, N)
    X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
    sp = torch.tensor(np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1), dtype=torch.float32)
    I = (slice(1, -1),) * 3
    res = {}
    with torch.no_grad():
        for t in (50.0, 100.0, 250.0, 500.0):
            inp = torch.cat([sp, torch.full((sp.shape[0], 1), t / T_END)], 1)
            P = model(inp).numpy().reshape(N, N, N).astype(np.float64)
            E = field_np(X, Y, Z, t, modes)
            res[f't{int(t)}'] = {
                'rel_l2_int_pct': 100 * np.linalg.norm((P - E)[I]) / np.linalg.norm(E[I]),
                'rel_l2_full_pct': 100 * np.linalg.norm(P - E) / np.linalg.norm(E),
                'linf_int': float(np.abs(P - E)[I].max()),
            }
        inp = torch.cat([sp, torch.ones((sp.shape[0], 1))], 1)
        for _ in range(2):
            model(inp)
        ts = []
        for _ in range(10):
            t0 = time.perf_counter(); model(inp); ts.append(time.perf_counter() - t0)
    res['inference_ms_median'] = 1e3 * float(np.median(ts))
    return res


def run(variant, bench, seed, adam_epochs, lbfgs_iters, out_dir):
    torch.manual_seed(seed); np.random.seed(seed)
    modes = MODES[bench]
    model = PINN(variant, modes)
    smp = Sampler(seed)
    draw = lambda: {'int': smp.interior(4000), 'bc': smp.boundary(400), 'ic': smp.initial(1000)}
    pts = draw()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    t0 = time.perf_counter()
    for ep in range(1, adam_epochs + 1):
        if ep > 1 and ep % 2000 == 0:
            pts = draw()
        opt.zero_grad(); loss = losses(model, pts, modes)[0]; loss.backward(); opt.step()
    t_adam = time.perf_counter() - t0
    pts = draw()
    lb = torch.optim.LBFGS(model.parameters(), max_iter=1, history_size=50, line_search_fn='strong_wolfe')

    def closure():
        lb.zero_grad(); l = losses(model, pts, modes)[0]; l.backward(); return l
    t1 = time.perf_counter()
    for _ in range(lbfgs_iters):
        lb.step(closure)
    t_lbfgs = time.perf_counter() - t1
    tot, lp, li, lbc = [float(v.detach()) for v in losses(model, pts, modes)]
    rec = {'variant': variant, 'benchmark': bench, 'seed': seed,
           'adam_epochs': adam_epochs, 'lbfgs_iters': lbfgs_iters,
           'train_time_s': t_adam + t_lbfgs,
           'final_loss': {'total': tot, 'pde': lp, 'ic': li, 'bc': lbc},
           **evaluate(model, modes)}
    torch.save(model.state_dict(), os.path.join(out_dir, f'{variant}_{bench}_seed{seed}.pt'))
    return rec


def stats(v):
    v = np.asarray(v, float)
    return {'mean': v.mean(), 'sd': v.std(ddof=1) if len(v) > 1 else 0.0,
            'median': float(np.median(v)), 'min': v.min(), 'max': v.max(), 'n': len(v)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--variants', nargs='+', default=['soft', 'hard'])
    ap.add_argument('--benchmarks', nargs='+', default=['single_mode', 'multi_mode'])
    ap.add_argument('--adam', type=int, default=4000)
    ap.add_argument('--lbfgs', type=int, default=300)
    ap.add_argument('--out', default='outputs/v3_pinn')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, 'pinn_v3_summary.json')
    runs = json.load(open(path))['runs'] if os.path.exists(path) else []
    done = {(r['variant'], r['benchmark'], r['seed']) for r in runs}
    for bench in a.benchmarks:
        for var in a.variants:
            for s in a.seeds:
                if (var, bench, s) in done:
                    continue
                print(f'== {var} {bench} seed {s}', flush=True)
                r = run(var, bench, s, a.adam, a.lbfgs, a.out)
                print(f"   train {r['train_time_s']:.1f}s  err@500 {r['t500']['rel_l2_int_pct']:.3f}%", flush=True)
                runs.append(r)
                summary = {}
                for b in a.benchmarks:
                    for v in a.variants:
                        rs = [x for x in runs if x['benchmark'] == b and x['variant'] == v]
                        if rs:
                            summary[f'{v}/{b}'] = {
                                'rel_l2_int_pct_t500': stats([x['t500']['rel_l2_int_pct'] for x in rs]),
                                'rel_l2_full_pct_t500': stats([x['t500']['rel_l2_full_pct'] for x in rs]),
                                'train_time_s': stats([x['train_time_s'] for x in rs]),
                                'inference_ms': stats([x['inference_ms_median'] for x in rs])}
                env = {'python': platform.python_version(), 'torch': torch.__version__,
                       'numpy': np.__version__, 'threads': torch.get_num_threads(),
                       'platform': platform.platform(), 'processor': platform.processor()}
                json.dump({'environment': env, 'summary': summary, 'runs': runs}, open(path, 'w'), indent=1, default=float)
    print('done ->', path)
