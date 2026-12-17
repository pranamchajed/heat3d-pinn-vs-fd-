# 3D Transient Heat Conduction: PINNs vs. Finite Differences at Matched Accuracy

Code and results for the paper *"Accuracy-Matched Cost of Physics-Informed Neural Networks versus Finite-Difference Solvers for 3D Transient Heat Conduction"* (P. Chajed).

We solve ∂T/∂t = α∇²T on the unit cube with T = 0 on the boundary, α = 1e-4 m²/s, up to t = 500 s. The methods compared are:

- **FTCS**: explicit finite differences (first order in time, stable for r ≤ 1/6)
- **Douglas–Gunn ADI**: implicit, with three tridiagonal sweeps per step (second order)
- **PINN, soft constraints**: the network is penalised for violating the initial and boundary conditions
- **PINN, hard constraints**: T = T₀ + t̃·B(x)·N(x, t̃), which satisfies the initial and boundary conditions exactly

All methods are checked against exact solutions: one eigenmode, a sum of four modes, and a Gaussian pulse.

## Main results (5 seeds per PINN)

| Method (32³ grid, t = 500 s) | Interior rel. L2 error |
|---|---|
| FTCS | 0.215 % |
| Douglas–Gunn ADI | 0.127 % |
| PINN, soft constraints (median) | 4.18 % |
| PINN, hard constraints (median) | 0.46 % |

At matched accuracy, ADI on a coarse grid, interpolated to the same 32³ points, is as fast as or faster than a single PINN forward pass. So measured against ADI, PINN training never pays for itself. See `paper_figures/fig_workprecision.pdf`.

## Install

```bash
pip install -r requirements.txt
```
Tested with Python 3.10 (original runs) and 3.13 (paper results) on CPU. No GPU is needed.

## Reproduce

| Step | Command | Time (CPU) |
|---|---|---|
| Unit and validation tests | `python -m pytest -q` | ~20 s |
| Canonical FTCS / ADI / PINN benchmark | `python benchmarks/compare.py` | minutes |
| Convergence studies | `python benchmarks/run_convergence_study.py` | minutes |
| Gaussian benchmark | `python benchmarks/run_gaussian_benchmark.py` | < 1 min |
| ADI temporal order (multi-mode) | `python benchmarks/run_temporal_multimode.py` | < 1 min |
| ADI stress test | `python benchmarks/run_stress_benchmark.py` | < 1 min |
| Time-scaling ablation (PINN) | `python benchmarks/run_time_scaling_ablation.py` | ~15 min |
| **PINN soft vs. hard, 5 seeds** | `python benchmarks/run_pinn_v3.py` | ~1 h |
| PINN inference timing | `python benchmarks/time_pinn_inference.py outputs/v3_pinn` | < 1 min |
| Canonical FTCS / ADI timing | `python benchmarks/time_canonical.py outputs/v3_timing/canonical_timing.json` | < 1 min |
| **Matched-accuracy FD study** | `python benchmarks/run_matched_accuracy.py outputs/v3_matched/matched.json` | ~1 min |
| Paper figures | `python benchmarks/make_paper_figures.py outputs paper_figures` | < 1 min |
| Paper numbers + work–precision and PINN-time figures | `python benchmarks/make_paper_numbers.py outputs/v3_pinn/pinn_v3_summary.json outputs/v3_matched/matched.json paper_figures outputs/v3_pinn/inference_retimed_ms.json` | seconds |

Run the timing scripts on an otherwise idle machine. The paper's timings were measured on an Intel Xeon @ 2.1 GHz (4 logical cores, Linux, Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, PyTorch 2.15.0 CPU). Timings depend on hardware; accuracies do not, and with a fixed seed the PINN training is reproduced bit for bit on the same machine.

Note: `run_pinn_v3.py` saves all 20 trained models; this repository keeps only the two shown in the error-map figure (`outputs/v3_pinn/*.pt`) to stay small.

## Layout

```
solver_3d/     FTCS and Douglas–Gunn ADI solvers, analytical solutions, utilities
pinn/          original PINN (model, sampler, losses, training, evaluation)
benchmarks/    all experiment and figure scripts (run_pinn_v3.py = soft/hard PINN study)
configs/       YAML configurations
tests/         automated tests
outputs/       saved results (JSON/NPZ) for every number in the paper
paper_figures/ figures used in the paper
```

## Citation

If you use this code, please cite the paper (citation to be added after publication).

## License

MIT. See `LICENSE`.
