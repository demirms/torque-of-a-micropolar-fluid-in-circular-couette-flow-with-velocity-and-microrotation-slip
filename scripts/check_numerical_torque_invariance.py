"""Torque invariance: r^2 T + g r psi' evaluated at r = 1, 1.5, kappa from analytical and numerical fields equals -(2+Delta_m) C4.

Paper items: Eqs. (20)-(21), Sect. 3.3

Consistency of the torque invariant (Eq. (20)) and the closed form (Eq. (21)). For each parameter set the torque
is computed in three ways:
    G_an(r)  : from the analytical fields, r^2 T + (Dm/lm^2) r psi', at r = 1, 1.5, kappa
    G_num(r) : from independent numerical fields (solve_bvp with tol 1e-8 and Chebyshev with N = 24)
    G_closed : -(2+Dm) C4 (closed form)
The difference of the wall torque at the inner and the outer cylinder is printed, and so are the force-stress
contribution (r^2 T) and the couple-stress contribution (Dm/lm^2 r psi') separately (to show that r^2 T alone
is not constant).

Run: python scripts/check_numerical_torque_invariance.py
"""
import numpy as np
from solver_closed_form import ClosedFormSolution
from check_numerical_bvp_closed_form import bvp_vpsi, cheb_vpsi, G_from

parameter_sets = [(2, 0.5, 2, 0.0), (2, 0.5, 2, 0.1), (2, 0.5, 2, 0.5), (2, 0.5, 2, 1.0),
                  (2, 5.0, 2, 0.1), (2, 0.01, 2, 0.1), (2, 0.5, 10, 0.1), (2, 0.5, 0.5, 0.1), (1.2, 1.0, 5, 0.3), (4, 2.0, 3, 0.05)]
print("kap  Dm    lm   ls1  | G_closed          | max_r|G_an(r)-G_closed| | G_bvp(1)-G_bvp(1.5)  G_bvp(1)-G_bvp(k)  G_bvp(1)-G_kap | G_ch(1)-G_ch(k)  G_ch(1)-G_kap")
for (k, Dm, lm, l) in parameter_sets:
    s = ClosedFormSolution(k, Dm, lm, l)
    rr = np.linspace(1, k, 201)
    Gk = s.G_closed()
    ea = np.max(abs(s.G_r(rr) - Gk))
    sb = bvp_vpsi(k, Dm, lm, l, Dm * l, 1e-8)
    g = [G_from(rq, *sb.sol(rq), Dm, lm) for rq in (1.0, 1 + 0.5 * (k - 1), k)]
    r, x, v, p, dv, dp = cheb_vpsi(k, Dm, lm, l, Dm * l, 24)
    gc1 = G_from(r[-1], v[-1], dv[-1], p[-1], dp[-1], Dm, lm); gck = G_from(r[0], v[0], dv[0], p[0], dp[0], Dm, lm)
    print(f"{k:3.1f} {Dm:5.2f} {lm:4.1f} {l:4.2f} | {Gk:.12f} | {ea:.1e}                  | {g[0]-g[1]:+.1e}             {g[0]-g[2]:+.1e}          {g[0]-Gk:+.1e}   | {gc1-gck:+.1e}         {gc1-Gk:+.1e}")

print("\nSplit of the contributions (kap=2, Dm=0.5, lm=2, ls1=0.1): r^2 T is not constant, the sum is")
s = ClosedFormSolution(2, 0.5, 2, 0.1)
for rq in [1.0, 1.25, 1.5, 1.75, 2.0]:
    f = rq**2 * s.T(rq)[0]; c = 0.5 / 4 * rq * s.dpsi(rq)[0]
    print(f"   r={rq:4.2f}: r^2 T = {f:+.8f}   (Dm/lm^2) r psi' = {c:+.8f}   sum = {f + c:+.10f}")
