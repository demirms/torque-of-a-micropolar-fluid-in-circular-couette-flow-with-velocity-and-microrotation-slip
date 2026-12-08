"""Power balance (27) over the parameter scans (80 688 cases): positive input power, non-negative bulk and wall terms, closure within 2.0e-12.

Paper items: Eq. (27), Sect. 3.2

Second-law / power-balance check for the wall condition (c) and independent slip parameters ls1, ls2 over the
whole (ls1, ls2) grid. Dimensionless power balance (chi = 1, n = 0, om2 = 0):
    P = -G = int_1^kap Phi r dr + D_in + D_out
    Phi   = (1+Dm/2) gd^2 + 2 Dm (om/2 - psi)^2 + (Dm/lm^2) psi'^2 >= 0 ,  gd = v' - v/r, om = v' + v/r
    D_in  = ls1 T(1)^2 + g ls2 psi'(1)^2 >= 0 ,  D_out = kap [ls1 T(kap)^2 + g ls2 psi'(kap)^2] >= 0
The volume integral is evaluated independently by composite Gauss-Legendre quadrature (16 subintervals x 24
points) and compared with P. Scan: kap = 1.25, 2, 4; Dm = 0.01, 0.5, 5, 10; lm = 0.5, 2, 10, 30;
ls1, ls2 = 41 x 41 log-spaced points in [1e-3, 1e2] (80 688 cases). The same check is repeated on the
parameter sets of the torque map (101 x 101), solver_slip_grid.PARAMETER_SETS.

Run: python scripts/check_numerical_power_balance_scans.py
"""
import itertools
import time
import numpy as np
from solver_slip_grid import solve_grid, basis_rows, PARAMETER_SETS

xg, wg = np.polynomial.legendre.leggauss(24)


def quadrature_nodes(kap, nsub=16):
    e = np.linspace(1, kap, nsub + 1)
    r = np.concatenate([0.5 * (e[i + 1] - e[i]) * xg + 0.5 * (e[i + 1] + e[i]) for i in range(nsub)])
    w = np.concatenate([0.5 * (e[i + 1] - e[i]) * wg for i in range(nsub)])
    return r, w


def balance(kap, Dm, lm, L1, L2):
    R, C = solve_grid(kap, Dm, lm, L1, L2)
    C = C.reshape(-1, 4)
    r, w = quadrature_nodes(kap)
    V, Vp, P, Pp, T = basis_rows(kap, Dm, lm, r)
    v, dv, p, dp = C @ V.T, C @ Vp.T, C @ P.T, C @ Pp.T
    gd, om = dv - v / r, dv + v / r
    Phi = (1 + Dm / 2) * gd**2 + 2 * Dm * (om / 2 - p)**2 + Dm / lm**2 * dp**2
    bulk = (Phi * r) @ w
    Pm = -R["G"].ravel()
    g = Dm / lm**2
    l1, l2 = np.asarray(L1).ravel(), np.asarray(L2).ravel()
    Din = l1 * R["T1"].ravel()**2 + g * l2 * R["dpsi1"].ravel()**2
    Dout = kap * (l1 * R["Tk"].ravel()**2 + g * l2 * R["dpsik"].ravel()**2)
    return Pm, bulk, Din, Dout, Phi.min()


if __name__ == "__main__":
    t0 = time.time()
    ls = np.logspace(-3, 2, 41)
    L1, L2 = np.meshgrid(ls, ls)
    print("1) General scan (41 x 41 x 3 kap x 4 Dm x 4 lm)")
    N = 0; minP = np.inf; minH = np.inf; minPhi = np.inf; minW = np.inf; maxrel = 0; worst = None
    for kap, Dm, lm in itertools.product([1.25, 2.0, 4.0], [0.01, 0.5, 5.0, 10.0], [0.5, 2.0, 10.0, 30.0]):
        Pm, bulk, Din, Dout, phimin = balance(kap, Dm, lm, L1, L2)
        rel = np.abs(Pm - bulk - Din - Dout) / Pm
        N += Pm.size
        minP = min(minP, Pm.min()); minH = min(minH, bulk.min()); minPhi = min(minPhi, phimin)
        minW = min(minW, Din.min(), Dout.min())
        if rel.max() > maxrel:
            k = np.argmax(rel); maxrel = rel.max(); worst = (kap, Dm, lm, float(L1.ravel()[k]), float(L2.ravel()[k]))
    print(f"  number of cases: {N}")
    print(f"  min P_motor = min(-G) = {minP:.3e}  (must be > 0)")
    print(f"  min bulk dissipation = {minH:.3e};  min Phi (at nodes) = {minPhi:.3e};  min wall term = {minW:.3e}")
    print(f"  max |P - bulk - D_in - D_out| / P = {maxrel:.1e}  (worst case: kap, Dm, lm, ls1, ls2 = {worst})")

    print("\n2) Parameter sets of the torque map (101 x 101)")
    lsm = np.logspace(-3, 2, 101)
    M1, M2 = np.meshgrid(lsm, lsm)
    for name, (kap, Dm, lm) in PARAMETER_SETS.items():
        Pm, bulk, Din, Dout, phimin = balance(kap, Dm, lm, M1, M2)
        rel = np.abs(Pm - bulk - Din - Dout) / Pm
        print(f"  {name}: min P = {Pm.min():.4e}, min bulk/P = {(bulk / Pm).min():.3e}, max relative closure = {rel.max():.1e}, "
              f"D_in, D_out >= 0: {bool((Din >= 0).all() and (Dout >= 0).all())}")
    print(f"\nElapsed time {time.time() - t0:.1f} s")
