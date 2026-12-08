"""Runs the scripts of the repository one after the other and records their console output.

Usage (from the repository root):
    python run_all.py                  quick scripts only (about 15 minutes)
    python run_all.py --heavy          quick scripts, then the heavy scripts (about 45 minutes more)
    python run_all.py --only NAME ...  only the named scripts (file stems), in the given order

The console output of every script is written to outputs/<script>.txt. Scripts run sequentially, one
process at a time, with OPENBLAS_NUM_THREADS=1. Standard library only.
The listed order matters: some scripts read the data or the recorded output of an earlier one.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

QUICK = [
    # solvers are modules and need no run; their self-tests are run here
    "solver_closed_form", "solver_wall_conditions", "solver_four_slip_lengths",
    # symbolic checks
    "check_symbolic_field_equations", "check_symbolic_closed_form", "check_symbolic_torque_invariant",
    "check_symbolic_perfect_slip_limits", "check_symbolic_slip_sensitivity", "check_symbolic_wall_condition",
    "check_symbolic_wall_thermodynamics", "check_symbolic_two_radius_limit",
    "check_symbolic_two_radius_limit_wall_conditions", "check_symbolic_identity_plane_couette",
    "check_symbolic_literature_equivalences",
    # numerical checks
    "check_numerical_bvp_closed_form", "check_numerical_bvp_wall_conditions",
    "check_numerical_limits_and_sensitivities", "check_numerical_bvp_four_slip_lengths",
    "check_numerical_collocation_vs_closed_form", "check_numerical_limit_cases",
    "check_numerical_torque_invariance", "check_numerical_pressure", "check_numerical_weng_no_slip",
    "check_numerical_power_balance", "check_numerical_wall_dissipation_sign",
    "check_numerical_power_balance_scans", "check_numerical_power_balance_four_slip_lengths",
    # figures and tables
    "fig1_schematic", "fig2_torque_vs_slip", "fig3_torque_map_regimes", "fig4_one_wall_slip",
    "fig5_two_radius_slip", "tab2_benchmark_values",
    # numbers quoted in the text
    "results_wall_condition_comparison", "results_small_slip_statements", "results_large_lm_narrow_gap",
    "results_asymptotic_slip_range", "results_asymptotic_validity_wide", "results_wall_condition_outcomes",
    "results_reference_case_numbers", "results_plateau_and_linear_torque", "results_physical_parameters",
    "results_internal_length_water",
]
HEAVY = [
    "check_symbolic_large_lm_asymptotics",       # about 8 minutes
    "check_symbolic_variational_identity",       # about 6 minutes
    "results_identifiability_two_radii",         # about 13 minutes
    "check_numerical_wall_dissipation_extended", # more than 20 minutes with one worker
]
# Not run here: check_numerical_weng_no_slip part (B) needs a user-supplied PDF (--weng-pdf PATH).


def run(stem):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    out = ROOT / "outputs" / f"{stem}.txt"
    out.parent.mkdir(exist_ok=True)
    t0 = time.time()
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        r = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / f"{stem}.py")], cwd=ROOT,
                           stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"{'OK    ' if r.returncode == 0 else 'ERROR '} {stem} ({time.time() - t0:.1f} s, exit {r.returncode})", flush=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heavy", action="store_true", help="also run the heavy scripts")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="run only these scripts")
    a = ap.parse_args()
    names = a.only or (QUICK + (HEAVY if a.heavy else []))
    ok = sum(run(n) for n in names)
    print(f"RESULT: {ok}/{len(names)} scripts finished without error")
    return 0 if ok == len(names) else 1


if __name__ == "__main__":
    sys.exit(main())
