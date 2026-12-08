"""Closed form versus two numerical solutions for six independent pairs (lambda_s1, lambda_s2).

Paper items: Sect. 3.3 (differences of at most 6.3e-14 for solve_bvp and 7.5e-12 for Chebyshev collocation).

kappa = 2, Delta_m = 0.5, lambda_m = 2; wall condition psi_w = Omega_w. The closed form
(WallConditionSolution) is compared with scipy solve_bvp (tolerance 1e-10) and with Chebyshev-Gauss-Lobatto
collocation (N = 32) on 2001 points; the torque invariant is also evaluated from the numerical fields at
r = 1 and r = 1.5. The table is written to data/check_numerical_collocation_vs_closed_form.csv
(read by results_plateau_and_linear_torque).

Run: python scripts/check_numerical_collocation_vs_closed_form.py
"""
import numpy as np

from check_numerical_bvp_closed_form import bary
from check_numerical_bvp_wall_conditions import bvp_genel, cheb_genel, G_from
from repo_paths import DATA_DIR
from solver_wall_conditions import WallConditionSolution

K, DM, LM = 2.0, 0.5, 2.0
print("Verification table (kappa=2, Dm=0.5, lm=2): closed form vs solve_bvp (tol 1e-10) vs Chebyshev N=32, 2001 points")
rows = []
RG = np.linspace(1, K, 2001)
for (l1, l2) in [(0.0, 0.0), (0.1, 0.05), (0.1, 0.5), (0.5, 0.05), (1.0, 1.0), (10.0, 0.05)]:
    s = WallConditionSolution(K, DM, LM, l1, l2)
    b = bvp_genel(K, DM, LM, l1, l2, 1.0, 0.0, 0.0)
    yb = b.sol(RG)
    r, x, v, p, dv, dp = cheb_genel(K, DM, LM, l1, l2, 1.0, 0.0, 0.0, 32)
    xe = 2 * (RG - 1) / (K - 1) - 1
    vc, pc = bary(x, v, xe), bary(x, p, xe)
    ev_b, ep_b = np.max(abs(yb[0] - s.v(RG))), np.max(abs(yb[2] - s.psi(RG)))
    ev_c, ep_c = np.max(abs(vc - s.v(RG))), np.max(abs(pc - s.psi(RG)))
    G1 = G_from(1.0, *b.sol(1.0), DM, LM); G15 = G_from(1.5, *b.sol(1.5), DM, LM)
    rows.append([l1, l2, ev_b, ep_b, ev_c, ep_c, s.G_closed(), G1, G15])
    print(f"  ls1={l1:5.2f} ls2={l2:5.2f}: bvp max|dv|={ev_b:.1e} max|dpsi|={ep_b:.1e}; cheb {ev_c:.1e} / {ep_c:.1e}; "
          f"G=-(2+Dm)C4={s.G_closed():.8f}, G_bvp(1)={G1:.8f}, G_bvp(1.5)={G15:.8f}")
np.savetxt(DATA_DIR / "check_numerical_collocation_vs_closed_form.csv", np.array(rows), delimiter=",", fmt="%.10e",
           header="ls1,ls2,bvp_max_dv,bvp_max_dpsi,cheb32_max_dv,cheb32_max_dpsi,G_closed,G_bvp_r1,G_bvp_r1.5", comments="")
print("written: data/check_numerical_collocation_vs_closed_form.csv")
print(f"largest difference of the numerical methods: bvp {max(max(r[2], r[3]) for r in rows):.1e}, "
      f"Chebyshev {max(max(r[4], r[5]) for r in rows):.1e}")
