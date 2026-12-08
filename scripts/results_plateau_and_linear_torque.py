"""Further numbers of Sect. 4: plateau 38.0 % at lambda_m = 0.5, finite inner/outer ratio 4.6, linear versus exact torque -2.474 and -2.930, maximum reduction 18.1 %, and the verification numbers read from recorded outputs.

Paper items: Sect. 4 (plateau 5.6 % and 38.0 % of the no-slip torque, Eq. (22); linear form of Eq. (30) -2.474 versus exact -2.930; finite-slip inner/outer ratio 4.6; maximum reduction 18.1 %, Eq. (24)); Sect. 3.3 (4.6e-14, 6.3e-14, 7.5e-12); Conclusion 2.

Recomputes the quoted numbers with the existing closed-form solver (FourSlipSolution, wall condition
psi_w = Omega_w; the solver is only imported). Reference case: kappa = 2, Delta_m = 0.5, lambda_m = 2, reference
slip (lambda_s1, lambda_s2) = (0.1, 0.05).
  0) Reference values: torque at the reference slip and small-slip coefficients.
  1) Small-slip derivative ratios versus finite-slip reduction ratios
       a) inner-only / outer-only VELOCITY slip (ls2 = 0.05 at both walls), ls1 = 1e-3, 0.01, 0.1, 0.5, 1
       d) value of the linearisation, Eq. (30) with the no-slip solution, at the reference slip and its
          difference from the exact G
  2) Plateau ratios G_i(ls2)/G0, ls2 = 0, 0.05; lm = 0.5, 2, 10 (kap = 2, Dm = 0.5)
  3) Verification numbers read from recorded outputs and data (run the scripts that produce them first):
       outputs/check_numerical_weng_no_slip.txt                  line "Largest difference (closed form)"
       outputs/check_numerical_limits_and_sensitivities.txt      line with "largest relative difference"
       data/check_numerical_collocation_vs_closed_form.csv       collocation versus closed form (Sect. 3.3)
  4) Limit (24) / no-slip torque reduction 1 - G_ii(ls1=0)/G0 for Dm = 0.5, 2, 5 and
       (kap, lm) = (2, 2), (2, 10), (2, 30), (1.1, 2), (1.1, 10), (1.1, 30).

Run: python scripts/results_plateau_and_linear_torque.py
"""
import csv
import re
import time
from repo_paths import DATA_DIR, OUTPUT_DIR
from solver_four_slip_lengths import FourSlipSolution, G_i, G_ii

t0 = time.time()
K, DM, LM = 2.0, 0.5, 2.0
L1R, L2R = 0.1, 0.05                      # reference slip


def S(*x, kap=K, Dm=DM, lm=LM):
    return FourSlipSolution(kap, Dm, lm, *x)


def G(*x, **kw):
    return float(S(*x, **kw).G_closed())


def Ge(l1, l2, **kw):                    # equal wall values
    return G(l1, l1, l2, l2, **kw)


G0 = Ge(0, 0)
print(f"Reference case kap={K}, Dm={DM}, lm={LM}; G0 (no slip) = {G0:.10f}")

# ---------------------------------------------------------------- 0
print("\n0) Reference values")
Gref = Ge(L1R, L2R)
sens0 = S(0, 0, 0, 0).sensitivities()
S1, S2 = sens0[0] + sens0[1], sens0[2] + sens0[3]
print(f"  G(0.1, 0.05)            = {Gref:.6f}")
print(f"  G_i(0.05)/G0            = {G_i(K, DM, LM, L2R, L2R) / G0:.4f}")
print(f"  S1 = dG/dls1 (at zero)  = {S1:.2f}")
print(f"  S2 = dG/dls2 (at zero)  = {S2:.2f}")
print(f"  inner/outer velocity  S1i/S1o     = {sens0[0] / sens0[1]:.3f}")
print(f"  inner/outer microrot. S2i/S2o     = {sens0[2] / sens0[3]:.3f}")
print(f"  S1/S2                   = {S1 / S2:.3f}")

# ---------------------------------------------------------------- 1
print("\n1) Derivative ratios and finite reduction ratios")
print("  a) VELOCITY slip, inner only / outer only; ls2i = ls2o = 0.05; Gr = G(0,0,0.05,0.05)")
Gr = G(0, 0, L2R, L2R)
sr = S(0, 0, L2R, L2R).sensitivities()
print(f"     Gr = {Gr:.8f}; derivative ratio at Gr, dG/dls1i / dG/dls1o = {sr[0] / sr[1]:.4f}")
print("     ls1      G_inner      G_outer      (Gr-G_inner)/(Gr-G_outer)   G_inner/G0   G_outer/G0")
for l in (1e-3, 0.01, 0.1, 0.5, 1.0):
    gi, go = G(l, 0, L2R, L2R), G(0, l, L2R, L2R)
    print(f"     {l:<7g}  {gi:.8f}  {go:.8f}  {(gi - Gr) / (go - Gr):10.4f}            {gi / G0:.4f}    {go / G0:.4f}")
print("  d) Linearisation, Eq. (30) with the no-slip solution")
for (l1, l2) in [(1e-3, 5e-4), (0.01, 0.005), (0.01, 0.05), (L1R, L2R), (0.5, 0.05)]:
    Gl = G0 + S1 * l1 + S2 * l2; Gx = Ge(l1, l2)
    print(f"     (ls1, ls2) = ({l1:g}, {l2:g}): G_lin = {Gl:.6f}, G_exact = {Gx:.6f}, relative error {100 * abs(Gl - Gx) / abs(Gx):.2f} %")
Gl = G0 + S1 * L1R + S2 * L2R
print(f"     reference: torque reduction linear {G0 - Gl:+.6f} vs exact {G0 - Gref:+.6f} (ratio {(Gl - G0) / (Gref - G0):.4f})")

# ---------------------------------------------------------------- 2
print("\n2) Plateau ratios G_i(ls2)/G0 (kap = 2, Dm = 0.5)")
print("     lm     G0              ls2 = 0          ls2 = 0.05")
for lm in (0.5, 2.0, 10.0):
    g0 = Ge(0, 0, lm=lm)
    p0, p5 = G_i(K, DM, lm, 0.0, 0.0), G_i(K, DM, lm, L2R, L2R)
    print(f"     {lm:<5g}  {g0:.8f}   {100 * p0 / g0:7.3f} %        {100 * p5 / g0:7.3f} %")

# ---------------------------------------------------------------- 3
print("\n3) Verification numbers (from recorded outputs and data)")
for fname, pattern in [("check_numerical_weng_no_slip.txt", r"Largest difference \(closed form\)"),
                       ("check_numerical_limits_and_sensitivities.txt", r"largest relative difference")]:
    path = OUTPUT_DIR / fname
    if not path.exists():
        print(f"  {fname}: recorded output not found")
        continue
    hits = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if re.search(pattern, line, re.IGNORECASE)]
    for line in hits or ["(line not found)"]:
        print(f"  {fname}: {line}")
csv_path = DATA_DIR / "check_numerical_collocation_vs_closed_form.csv"
if not csv_path.exists():
    print("  check_numerical_collocation_vs_closed_form.csv: not found")
else:
    with open(csv_path, newline="", encoding="utf-8") as fh:
        table = list(csv.DictReader(fh))
    bvp = max(float(r[c]) for r in table for c in ("bvp_max_dv", "bvp_max_dpsi"))
    cheb = max(float(r[c]) for r in table for c in ("cheb32_max_dv", "cheb32_max_dpsi"))
    print(f"  {csv_path.name}: largest difference {bvp:.2e} (solve_bvp), {cheb:.2e} (Chebyshev), {len(table)} rows")
print(f"  plateau 5.6 %: {100 * G_i(K, DM, LM, L2R, L2R) / G0:.3f} %;  inner/outer velocity ratio at zero slip {sens0[0] / sens0[1]:.3f}")

# ---------------------------------------------------------------- 4
print("\n4) Largest torque reduction by microrotation slip 1 - G_ii(ls1=0)/G0 (limit (24) / no-slip torque)")
print("   kap   lm     Dm=0.5    Dm=2     Dm=5      | G0 (Dm=0.5)     plateau G_i(0.05)/G0 (Dm=0.5)")
for kap, lm in [(2.0, 2.0), (2.0, 10.0), (2.0, 30.0), (1.1, 2.0), (1.1, 10.0), (1.1, 30.0)]:
    red = []
    for Dm in (0.5, 2.0, 5.0):
        g0 = Ge(0, 0, kap=kap, Dm=Dm, lm=lm)
        red.append(100 * (1 - G_ii(kap, Dm, 0.0, 0.0) / g0))
    g0 = Ge(0, 0, kap=kap, Dm=0.5, lm=lm)
    print(f"   {kap:4.2f} {lm:5.1f}   " + "  ".join(f"{r_:6.2f} %" for r_ in red) + f"  | {g0:.6f}     {100 * G_i(kap, 0.5, lm, L2R, L2R) / g0:.3f} %")
print(f"\nElapsed {time.time() - t0:.1f} s")
