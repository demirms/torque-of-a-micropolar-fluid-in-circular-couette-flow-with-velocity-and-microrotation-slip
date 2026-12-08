"""Power balance with separate slip lengths at each wall: Fig. 4 curves, 20 000 random sets and 768 corner cases.

Paper items: Eqs. (27)-(28), Sect. 3.2, Fig. 4

Second-law / power-balance check with separate slip lengths at each wall. Same balance as in
check_numerical_power_balance_scans (condition (c), om2 = 0), with the wall terms taken per wall:
    P = -G = int_1^kap Phi r dr + D_in + D_out
    Phi   = (1+Dm/2) gd^2 + 2 Dm (om/2 - psi)^2 + (Dm/lm^2) psi'^2 ,  gd = v' - v/r, om = v' + v/r
    D_in  = ls1i T(1)^2 + g ls2i psi'(1)^2 ,  D_out = kap [ls1o T(kap)^2 + g ls2o psi'(kap)^2]
The volume integral uses the same rule as check_numerical_power_balance_scans (composite Gauss-Legendre 16 x 24).
Cases:
  (1) all curve points of the Fig. 4 example (6 families x 201 points + plateaus, oo = 1e8);
  (2) 20 000 random (kap, Dm, lm, ls1i, ls1o, ls2i, ls2o), log-uniform, seed 20261001;
  (3) extreme asymmetric corners: each ls in {0, 1e-3, 1e2, 1e8}, 4^4 = 256 combinations, 3 sets.
Also the dissipation shares of the inner/outer wall (for the Fig. 4 example).

Run: python scripts/check_numerical_power_balance_four_slip_lengths.py
"""
import itertools
import time
import numpy as np
from solver_four_slip_lengths import FourSlipSolution

xg, wg = np.polynomial.legendre.leggauss(24)


def quadrature_nodes(kap, nsub=16):
    """Same rule as check_numerical_power_balance_scans.quadrature_nodes (not imported: that module needs the grid solver)."""
    e = np.linspace(1, kap, nsub + 1)
    r = np.concatenate([0.5 * (e[i + 1] - e[i]) * xg + 0.5 * (e[i + 1] + e[i]) for i in range(nsub)])
    w = np.concatenate([0.5 * (e[i + 1] - e[i]) * wg for i in range(nsub)])
    return r, w


def balance(kap, Dm, lm, x):
    s = FourSlipSolution(kap, Dm, lm, *x)
    r, w = quadrature_nodes(kap)
    v, dv, p, dp = s.v(r), s.dv(r), s.psi(r), s.dpsi(r)
    gd, om = dv - v / r, dv + v / r
    Phi = (1 + Dm / 2) * gd**2 + 2 * Dm * (om / 2 - p)**2 + Dm / lm**2 * dp**2
    bulk = (Phi * r) @ w
    Din, Dout = s.wall_dissipations()
    P = -s.G_closed()
    return P, bulk, Din, Dout, Phi.min()


def scan(cases):
    minP = minH = minPhi = minW = np.inf; maxrel = 0.0; n = 0
    for (kap, Dm, lm, x) in cases:
        P, h, a, b, ph = balance(kap, Dm, lm, x)
        n += 1; minP = min(minP, P); minH = min(minH, h); minPhi = min(minPhi, ph); minW = min(minW, a, b)
        maxrel = max(maxrel, abs(P - h - a - b) / P)
    return n, minP, minH, minPhi, minW, maxrel


def report(name, R):
    n, minP, minH, minPhi, minW, maxrel = R
    print(f"  {name}: {n} cases; min P = {minP:.3e}; min bulk = {minH:.3e}; min Phi = {minPhi:.3e}; "
          f"min wall term = {minW:.3e}; max |P - bulk - D_in - D_out|/P = {maxrel:.1e}")


if __name__ == "__main__":
    t0 = time.time()
    K, DM, LM, INF = 2.0, 0.5, 2.0, 1e8
    xs = list(np.logspace(-3, 2, 201)) + [INF]
    L1 = []
    for l in xs:
        L1 += [(K, DM, LM, (l, 0, .05, .05)), (K, DM, LM, (0, l, .05, .05)), (K, DM, LM, (l, l, .05, .05)),
               (K, DM, LM, (.1, .1, l, 0)), (K, DM, LM, (.1, .1, 0, l)), (K, DM, LM, (.1, .1, l, l))]
    print("1) Fig. 4 example (asymmetric slip curves)")
    report("Fig. 4", scan(L1))

    print("2) Random separate slip lengths")
    rng = np.random.default_rng(20261001)
    L2 = []
    for _ in range(20000):
        L2.append((float(rng.choice([1.25, 2.0, 4.0])), 10**rng.uniform(-2, 1), 10**rng.uniform(-0.5, 1.5), tuple(10**rng.uniform(-3, 2, 4))))
    report("random", scan(L2))

    print("3) Extreme asymmetric corners")
    L3 = [(kap, Dm, lm, x) for (kap, Dm, lm) in [(2, .5, 2), (1.25, 5, 10), (4, .01, .5)]
          for x in itertools.product([0.0, 1e-3, 1e2, INF], repeat=4)]
    report("corners", scan(L3))

    print("\n4) Dissipation shares D_in/P, D_out/P, bulk/P for the Fig. 4 example")
    for x in [(.1, 0, .05, .05), (0, .1, .05, .05), (.1, .1, .05, .05), (10, 0, .05, .05), (0, 10, .05, .05), (INF, 0, .05, .05), (0, INF, .05, .05),
              (.1, .1, 1, 0), (.1, .1, 0, 1)]:
        P, h, a, b, _ = balance(K, DM, LM, x)
        print(f"  ls = {x}: P = {P:.6f}, bulk/P = {h / P:.4f}, D_in/P = {a / P:.4f}, D_out/P = {b / P:.4f}")
    print(f"\nElapsed time {time.time() - t0:.1f} s")
