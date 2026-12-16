"""Run the analyses behind the paper in order.

    python analysis/run_all.py --simulated   no study data needed: tests, positive controls, power, rotation check
    python analysis/run_all.py               everything above, then all analyses of saved predictions

The second form reads the predictions listed in the README from result/. The dental radiographs, ages and
per-image dental predictions are restricted and are not distributed, so outside users can reproduce the
simulated part and, after training on OpenBHB and BRAR, the public part.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIMULATED = [["-m", "pytest", "-q", "tests"],
             ["analysis/flexible_audit.py", "--control"],
             ["analysis/rotation_validation.py"]]
SAVED = [["experiments/dental_seeds/02_dental_seeds_analysis.py"],
         ["experiments/dental_isolated_calibration/02_isolated_calibration_analysis.py"],
         ["experiments/brain_mri/03_d2_analysis.py"],
         ["experiments/brain_mri/04_d2_ensemble.py"],
         ["experiments/laplace_e2e/02_f0090_analysis.py"],
         ["experiments/brain_beta_nll/02_f0092_analysis.py"],
         ["analysis/sensitivity.py"],
         ["analysis/beta_sensitivity.py"],
         ["analysis/revision_checks.py"],
         ["analysis/beta_extras.py"],
         ["analysis/width_theory_check.py"],
         ["analysis/reporting_intervals.py"],
         ["analysis/flexible_audit.py", "--boot", "400", "--tree-boot", "40"],
         ["analysis/flexible_audit.py", "--matched", "--boot", "400"],
         ["figures/make_fig3.py"],
         ["figures/make_figs.py"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simulated", action="store_true", help="only the steps that need no study data")
    ap.add_argument("--list", action="store_true", help="print the steps and stop")
    args = ap.parse_args()
    for step in SIMULATED + ([] if args.simulated else SAVED):
        print("$ python", *step, flush=True)
        if not args.list:
            subprocess.run([sys.executable, *step], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
