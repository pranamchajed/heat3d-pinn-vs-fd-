"""
Master Command-Line Interface (CLI)
===================================
3D Transient Heat Conduction: FTCS vs. Douglas-Gunn ADI vs. PINN

A unified entry point for running demos, reproducing numerical benchmarks,
conducting convergence studies, regenerating IEEE publication figures,
and executing the comprehensive verification test suite.

Usage Examples:
    python main.py                     # Runs the quickstart demo (< 2s)
    python main.py --demo              # Runs the quickstart demo
    python main.py --benchmark         # Runs 32^3 comparative benchmark
    python main.py --convergence       # Runs spatial & temporal convergence analysis
    python main.py --figures           # Regenerates 300 DPI publication figures
    python main.py --test              # Runs the 15-check automated audit suite
    python main.py --all               # Runs complete end-to-end evaluation pipeline
"""
import os
import sys
import argparse
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)


def run_demo():
    """Run the 2-second interactive quickstart demo."""
    import demo
    demo.main()


def run_benchmark():
    """Run the comprehensive 32^3 comparative benchmark."""
    print("\n" + "=" * 80)
    print("  EXECUTING COMPARATIVE BENCHMARK (FTCS vs ADI vs PINN, N=32)")
    print("=" * 80)
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, 'benchmarks', 'compare.py')]
    subprocess.run(cmd, check=True)


def run_convergence():
    """Run the spatial and temporal convergence study."""
    print("\n" + "=" * 80)
    print("  EXECUTING SPATIAL & TEMPORAL CONVERGENCE STUDY")
    print("=" * 80)
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, 'benchmarks', 'run_convergence_study.py')]
    subprocess.run(cmd, check=True)


def run_figures():
    """Regenerate all 300 DPI IEEE manuscript figures."""
    print("\n" + "=" * 80)
    print("  REGENERATING IEEE PUBLICATION FIGURES (300 DPI)")
    print("=" * 80)
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, 'benchmarks', 'generate_figures.py')]
    subprocess.run(cmd, check=True)


def run_multimode():
    """Run the multi-mode spatial eigenmodes comparative benchmark."""
    print("\n" + "=" * 80)
    print("  EXECUTING MULTI-MODE EIGENMODES BENCHMARK")
    print("=" * 80)
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, 'benchmarks', 'run_multi_mode.py')]
    subprocess.run(cmd, check=True)


def run_verify_adi():
    """Run independent Douglas-Gunn ADI mathematical verification."""
    print("\n" + "=" * 80)
    print("  EXECUTING DOUGLAS-GUNN ADI MATHEMATICAL VERIFICATION")
    print("=" * 80)
    cmd = [sys.executable, os.path.join(PROJECT_ROOT, 'benchmarks', 'verify_adi_math.py')]
    subprocess.run(cmd, check=True)


def run_tests():
    """Run the comprehensive 18-check audit test suite."""
    print("\n" + "=" * 80)
    print("  RUNNING COMPREHENSIVE REPOSITORY AUDIT SUITE")
    print("=" * 80)
    audit_script = os.path.join(PROJECT_ROOT, 'scratch', 'final_audit.py')
    cmd = [sys.executable, audit_script]
    subprocess.run(cmd, check=True)


def run_all():
    """Execute all pipelines in full sequence."""
    print("\n" + "#" * 80)
    print("  RUNNING FULL END-TO-END EVALUATION PIPELINE")
    print("#" * 80)
    run_verify_adi()
    run_benchmark()
    run_multimode()
    run_convergence()
    run_figures()
    run_tests()
    run_demo()
    print("\n" + "#" * 80)
    print("  ALL PIPELINES EXECUTED SUCCESSFULLY")
    print("#" * 80 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="3D Transient Heat Conduction: FTCS vs. Douglas-Gunn ADI vs. PINN Benchmark Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                  # Quick demo with visual output
  python main.py --demo           # Quick demo
  python main.py --benchmark      # Run 32^3 comparative benchmark (Single Mode)
  python main.py --multimode      # Run multi-mode spatial eigenmodes benchmark
  python main.py --verify-adi     # Run independent Douglas-Gunn ADI math verification
  python main.py --convergence    # Run spatial/temporal convergence study
  python main.py --figures        # Regenerate IEEE paper figures
  python main.py --test           # Run 18-test automated verification audit
  python main.py --all            # Run the complete end-to-end pipeline
        """
    )
    parser.add_argument('--demo', action='store_true', help="Run quickstart demo (<2s)")
    parser.add_argument('--benchmark', action='store_true', help="Run 32^3 comparative benchmark (Single Mode)")
    parser.add_argument('--multimode', action='store_true', help="Run multi-mode eigenmodes benchmark")
    parser.add_argument('--verify-adi', action='store_true', help="Run independent Douglas-Gunn ADI math verification")
    parser.add_argument('--convergence', action='store_true', help="Run spatial & temporal convergence study")
    parser.add_argument('--figures', action='store_true', help="Regenerate publication figures")
    parser.add_argument('--test', action='store_true', help="Run 18-check audit suite")
    parser.add_argument('--all', action='store_true', help="Run all stages in sequence")

    return parser.parse_args()


def main():
    args = parse_args()

    # If no flags are provided, default to --demo
    if not any([args.demo, args.benchmark, args.multimode, args.verify_adi, args.convergence, args.figures, args.test, args.all]):
        print("No action specified. Running quickstart demo by default (use --help for options)...\n")
        run_demo()
        return

    if args.all:
        run_all()
        return

    if args.verify_adi:
        run_verify_adi()
    if args.benchmark:
        run_benchmark()
    if args.multimode:
        run_multimode()
    if args.convergence:
        run_convergence()
    if args.figures:
        run_figures()
    if args.test:
        run_tests()
    if args.demo:
        run_demo()


if __name__ == '__main__':
    main()
