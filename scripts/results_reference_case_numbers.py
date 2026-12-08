"""Derived numbers of Sect. 4 for the reference case (percentages, ratios, apparent viscosity) evaluated from the closed-form solvers, and the no-slip comparison with Weng et al. read from its recorded output.

Paper items: Sect. 4 (plateau 5.6 %, maximum reduction by microrotation slip 18.1 %, small-slip coefficients 14.86 and 2.23 with ratio 6.7, boundary 0.31, share 0.18, one-wall ratios 5.7, 25, 0.084, 0.112, wall-condition differences 14.5 %, 22.2 %, 1.35 %, apparent viscosities 1.527, 1.099, 1.250); Sect. 3.3 (agreement 4.6e-14 with Weng et al.); Conclusions 2 and 5.

Recomputes, from the closed-form solvers, the derived numbers used in the text of Sect. 4 that are not printed
directly by the other scripts. No new physics; only an evaluation of the existing solution. Reference case:
kappa = 2, Delta_m = 0.5, lambda_m = 2.
  1) Torque reduction 1 - G_ii/G0 by limit (ii) (lambda_s2 -> oo, lambda_s1 = 0), Delta_m = 0.5, 2, 5.
  2) Ratio of the limit (i) plateaus to the no-slip torque (lambda_s2 = 0, 0.05) and L_q.
  3) Apparent viscosity: the torque interpreted with the Newtonian formula, mu_app/mu_v = G/G_N0
     (no-slip Newtonian torque).
  4) Small-slip coefficients S1, S2 and their ratio; inner/outer sensitivity ratios (reference case).
  5) Percentage differences of the wall-condition torques and the range of v(1) at lambda_s1 = 0.1.
  6) Asymmetric slip: single-wall torque reductions at lambda_s1 = 0.1; effect of microrotation slip at the
     outer wall.
  7) Upper bound of the share of microrotation slip along the curve lambda_s2 = Delta_m lambda_s1
     (lambda_m = 2).
  8) Comparison with Weng et al. (2009): the table of maximum differences per case and zeta is read from the
     recorded output outputs/check_numerical_weng_no_slip.txt (run that script first).

Run: python scripts/results_reference_case_numbers.py
"""
import re
import numpy as np
from repo_paths import OUTPUT_DIR
from solver_wall_conditions import WallConditionSolution
from solver_four_slip_lengths import FourSlipSolution, Lq_np, G_N, G_ii, G_i

INF = 1e8
kap, lm = 2.0, 2.0


def G(kap, Dm, lm, l1i, l1o, l2i, l2o):
    return float(FourSlipSolution(kap, Dm, lm, l1i, l1o, l2i, l2o).G_closed())


print("1) Limit (ii), lambda_s1 = 0: G_ii/G0 and torque reduction")
for Dm in (0.5, 2.0, 5.0):
    G0 = G(kap, Dm, lm, 0, 0, 0, 0)
    Gii = G_ii(kap, Dm, 0.0, 0.0)
    print(f"  Dm={Dm}: G0={G0:.6f}  G_ii={Gii:.6f}  G_ii/G0={Gii/G0:.4f}  reduction={100*(1-Gii/G0):.1f} %")

print("\n2) Limit (i) plateaus (reference case)")
Dm = 0.5
G0 = G(kap, Dm, lm, 0, 0, 0, 0)
print(f"  L_q = {Lq_np(kap, Dm, lm):.4f}")
for l2 in (0.0, 0.05):
    Gi = G_i(kap, Dm, lm, l2, l2)
    print(f"  ls2={l2}: G_i={Gi:.4f}  G_i/G0={Gi/G0:.4f} ({100*Gi/G0:.1f} %)")
for lmx in (0.5, 10.0):
    G0x = G(kap, Dm, lmx, 0, 0, 0, 0)
    print(f"  lm={lmx}: G_i(0)/G0 = {G_i(kap, Dm, lmx, 0, 0)/G0x:.4f}")
print(f"  L_q/(1+kap) = {Lq_np(kap, Dm, lm)/(1+kap):.3f}")

print("\n3) Apparent viscosity mu_app/mu_v = G/G_N0 (kap=2, G_N0 = -8/3)")
GN0 = G_N(kap, 0, 0)
for (l1, l2, name) in [(0, 0, "no slip"), (0.1, 0.05, "reference slip"), (0, INF, "couple-stress-free wall"),
                       (INF, 0.05, "perfect velocity slip, ls2=0.05")]:
    Gx = G(kap, Dm, lm, l1, l1, l2, l2)
    print(f"  {name:34s}: G={Gx:.4f}  mu_app/mu_v={Gx/GN0:.4f}")
print(f"  1 + Dm/2 = {1+Dm/2:.4f}")

print("\n4) Small-slip coefficients (from the no-slip solution)")
S = FourSlipSolution(kap, Dm, lm, 0, 0, 0, 0).sensitivities()
S1, S2 = S[0] + S[1], S[2] + S[3]
print(f"  S1={S1:.3f}  S2={S2:.3f}  S1/S2={S1/S2:.2f}")
print(f"  inner/outer: velocity {S[0]/S[1]:.2f}, microrotation {S[2]/S[3]:.1f}")
print(f"  G ~ {G0:.4f} + {S1:.2f} ls1 + {S2:.2f} ls2")

print("\n5) Wall conditions (ls2 = Dm ls1)")
for l1 in (0.0, 0.1):
    Gs = {}
    v1 = {}
    for name, chi, n in [("a", 0.0, 0.0), ("b12", 0.0, 0.5), ("c", 1.0, 0.0)]:
        s = WallConditionSolution(kap, Dm, lm, l1, Dm * l1, chi=chi, n=n)
        Gs[name] = float(s.G_closed()); v1[name] = float(s.v(1.0)[0])
    print(f"  ls1={l1}: G_c/G_a-1 = {100*(Gs['c']/Gs['a']-1):.1f} %, G_c/G_b12-1 = {100*(Gs['c']/Gs['b12']-1):.1f} %, "
          f"range of v(1) = {100*(max(v1.values())-min(v1.values()))/min(v1.values()):.2f} %")

print("\n6) Asymmetric slip (ls2 = 0.05 at both walls)")
Gref = G(kap, Dm, lm, 0, 0, 0.05, 0.05)
for name, args in [("inner only", (0.1, 0, 0.05, 0.05)), ("outer only", (0, 0.1, 0.05, 0.05)), ("both walls", (0.1, 0.1, 0.05, 0.05))]:
    Gx = G(kap, Dm, lm, *args)
    print(f"  {name}: G/G0={Gx/G0:.4f}  reduction (relative to G0) {100*(1-Gx/G0):.1f} %, (relative to Gref) {100*(1-Gx/Gref):.1f} %")
Ga, Gb = G(kap, Dm, lm, 0.1, 0.1, 0, 0), G(kap, Dm, lm, 0.1, 0.1, 0, INF)
print(f"  microrotation slip of the outer wall 0 -> oo (ls1=0.1, inner ls2=0): G {Ga:.6f} -> {Gb:.6f}, change {100*(1-Gb/Ga):.2f} %")
for side, a in [("inner", (INF, 0, 0.05, 0.05)), ("outer", (0, INF, 0.05, 0.05))]:
    print(f"  perfect velocity slip at one wall ({side}): G/G0 = {G(kap, Dm, lm, *a)/G0:.3f}")

print("\n7) Curve ls2 = Dm ls1 (Dm = 0.5, 2, 5; lm = 2): largest share of microrotation-slip dissipation D_c/P, ls1 in [1e-3, 1e2]")
for Dm_ in (0.5, 2.0, 5.0):
    best = 0.0
    for l1 in np.logspace(-3, 2, 201):
        s = FourSlipSolution(kap, Dm_, lm, l1, l1, Dm_ * l1, Dm_ * l1)
        g = Dm_ / lm**2
        P = -float(s.G_closed())
        Dc = g * Dm_ * l1 * (s.dpsi(1.0)[0]**2 + kap * s.dpsi(kap)[0]**2)
        best = max(best, Dc / P)
    print(f"  Dm={Dm_}: max D_c/P = {best:.3f}")

print("\n8) Comparison with Weng et al. (2009): read from outputs/check_numerical_weng_no_slip.txt (maximum over mu)")
weng_file = OUTPUT_DIR / "check_numerical_weng_no_slip.txt"
if not weng_file.exists():
    print("  recorded output not found: run scripts/check_numerical_weng_no_slip.py first")
else:
    lines = weng_file.read_text(encoding="utf-8-sig").splitlines()
    kap_lm = {}
    for line in lines:
        m = re.match(r"\s+zeta = ([\d.]+): kappa = ([\d.]+), lm = ([\d.]+)", line)
        if m:
            kap_lm[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    A = {}
    for line in lines:
        m = re.match(r"\s+(A[12])\s+([\d.]+)\s+(-?[\d.]+)\s+\|\s+([\d.e+-]+)\s+([\d.e+-]+)\s+\|.*\|\s+(-?[\d.]+)\s*$", line)
        if m:
            d = A.setdefault((m.group(1), m.group(2)), dict(u=0.0, o=0.0, G0=None))
            d["u"] = max(d["u"], float(m.group(4))); d["o"] = max(d["o"], float(m.group(5)))
            if float(m.group(3)) == 0.0:
                d["G0"] = float(m.group(6))
    largest = [float(m.group(1)) for line in lines if (m := re.search(r"Largest difference \(closed form\):\s*([\d.e+-]+)", line))]
    print("  case zeta  kappa   lm      max|dv|   max|dpsi|  G(mu=0)")
    for cond in ("A1", "A2"):
        for z in ("0.90", "0.80", "0.70"):
            kl = kap_lm[str(float(z))]
            d = A[(cond, z)]
            print(f"  {cond}   {z}  {kl[0]:.4f}  {kl[1]:.3f}  {d['u']:.1e}   {d['o']:.1e}   {d['G0']:.4f}")
    print(f"  largest difference (closed form): {largest[0]:.2e}")
