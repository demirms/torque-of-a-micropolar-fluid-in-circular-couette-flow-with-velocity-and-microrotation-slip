"""solve_bvp check of the solution with four unequal slip lengths: 30 random parameter sets, torque agreement 1.1e-13.

Paper items: Sect. 3.3, Eq. (21), Eqs. (22), (24), Eq. (30)

Independent numerical check of the solution with separate slip lengths (solver_four_slip_lengths) and of its limit
formulas: scipy.integrate.solve_bvp (tol 1e-10); the BCs are written in terms of the fields (the row
identities are not used). f_ode is imported from check_numerical_limits_and_sensitivities and G_from from
check_numerical_bvp_wall_conditions.
  A) General: 30 random (kap, Dm, lm, ls1i, ls1o, ls2i, ls2o) (log-uniform [1e-3, 1e2], seed 20261001):
     G (r = 1 and r = kap), v(1), psi(1) - closed form vs bvp.
  B) Limit (ii): psi'(1) = psi'(kap) = 0 as direct BC, separate ls1i, ls1o - G vs G_ii; psi - omega/2.
  C) Limit (i): T(1) = T(kap) = 0 as direct BC, separate ls2i, ls2o - G vs G_i; coupling share g psi'(1)/G.
  D) Sensitivity per wall: bvp central difference (h = 1e-4 relative) vs the formulas of Eq. (30), 3 sets.

Run: python scripts/check_numerical_bvp_four_slip_lengths.py
"""
import time
import numpy as np
from scipy.integrate import solve_bvp
from check_numerical_limits_and_sensitivities import f_ode
from check_numerical_bvp_wall_conditions import G_from
from solver_four_slip_lengths import FourSlipSolution, G_i, G_ii


def bvp_four_slip(kap, Dm, lm, l1i, l1o, l2i, l2o, kind="general", tol=1e-10):
    T = lambda y, r: (1 + Dm) * y[1] - y[0] / r - Dm * y[2]
    if kind == "general":
        bc = lambda ya, yb: np.array([ya[0] - 1 - l1i * T(ya, 1.0), yb[0] + l1o * T(yb, kap),
                                      ya[2] - 1 - l2i * ya[3], yb[2] + l2o * yb[3]])
    elif kind == "ii":
        bc = lambda ya, yb: np.array([ya[0] - 1 - l1i * T(ya, 1.0), yb[0] + l1o * T(yb, kap), ya[3], yb[3]])
    else:  # "i"
        bc = lambda ya, yb: np.array([T(ya, 1.0), T(yb, kap), ya[2] - 1 - l2i * ya[3], yb[2] + l2o * yb[3]])
    r0 = np.linspace(1, kap, 11)
    y0 = np.vstack([(kap - r0) / (kap - 1), -np.ones_like(r0) / (kap - 1), 0.5 + 0 * r0, 0 * r0])
    s = solve_bvp(f_ode(Dm, lm), bc, r0, y0, tol=tol, bc_tol=tol * 1e-2, max_nodes=300000)
    assert s.status == 0, s.message
    return s


def Gb(s, kap, Dm, lm):
    y1, yk = s.sol(1.0), s.sol(kap)
    return G_from(1.0, *y1, Dm, lm), G_from(kap, *yk, Dm, lm)


if __name__ == "__main__":
    t0 = time.time()
    print("A) General separate slip: 30 random points, closed form (solver_four_slip_lengths) vs solve_bvp")
    rng = np.random.default_rng(20261001)
    eG = eGk = ev = ep = 0.0
    for k in range(30):
        kap = float(rng.choice([1.25, 2.0, 4.0])); Dm = 10**rng.uniform(-2, 1); lm = 10**rng.uniform(-0.5, 1.3)
        L = 10**rng.uniform(-3, 2, 4)
        A = FourSlipSolution(kap, Dm, lm, *L); s = bvp_four_slip(kap, Dm, lm, *L)
        g1, gk = Gb(s, kap, Dm, lm); y1 = s.sol(1.0); G = A.G_closed()
        eG = max(eG, abs(g1 - G) / abs(G)); eGk = max(eGk, abs(gk - G) / abs(G))
        ev = max(ev, abs(y1[0] - A.v(1.0)[0])); ep = max(ep, abs(y1[2] - A.psi(1.0)[0]))
        if k < 5:
            print(f"  #{k}: kap={kap}, Dm={Dm:.4f}, lm={lm:.4f}, ls=({', '.join(f'{x:.4g}' for x in L)}): G(closed)={G:+.10f}, G_bvp(1)={g1:+.10f}, G_bvp(kap)={gk:+.10f}")
    print(f"  30 points: max relative |dG| (r=1) = {eG:.1e}, (r=kap) = {eGk:.1e}; max|dv(1)| = {ev:.1e}; max|dpsi(1)| = {ep:.1e}")

    print("\nB) Limit (ii) direct BC psi'(1)=psi'(kap)=0, separate ls1i, ls1o")
    eB = 0.0
    for (kap, Dm, lm, a_, b_) in [(2, .5, 2, .1, 0), (2, .5, 2, 0, .1), (2, .5, 2, .3, 1.2), (4, 2, .5, .05, .5), (1.25, 1, 10, 1, .2)]:
        s = bvp_four_slip(kap, Dm, lm, a_, b_, 0, 0, kind="ii"); g1, gk = Gb(s, kap, Dm, lm); Gf = G_ii(kap, Dm, a_, b_)
        rr = np.linspace(1, kap, 401); y = s.sol(rr); dev = np.max(abs(y[2] - 0.5 * (y[1] + y[0] / rr)))
        e = max(abs(g1 - Gf), abs(gk - Gf)) / abs(Gf); eB = max(eB, e)
        print(f"  kap={kap}, Dm={Dm}, lm={lm}, ls1i={a_}, ls1o={b_}: G_ii={Gf:+.12f}, bvp={g1:+.12f}, relative {e:.1e}, max|psi-om/2|={dev:.1e}")
    print(f"  largest relative difference: {eB:.1e}")

    print("\nC) Limit (i) direct BC T(1)=T(kap)=0, separate ls2i, ls2o")
    eC = 0.0
    for (kap, Dm, lm, a_, b_) in [(2, .5, 2, .05, 0), (2, .5, 2, 0, .05), (2, .5, 2, .5, 2), (4, 2, .5, .01, .1), (1.25, 1, 10, 1, .3)]:
        s = bvp_four_slip(kap, Dm, lm, 0, 0, a_, b_, kind="i"); g1, gk = Gb(s, kap, Dm, lm); Gf = G_i(kap, Dm, lm, a_, b_)
        e = max(abs(g1 - Gf), abs(gk - Gf)) / abs(Gf); eC = max(eC, e)
        print(f"  kap={kap}, Dm={Dm}, lm={lm}, ls2i={a_}, ls2o={b_}: G_i={Gf:+.12f}, bvp={g1:+.12f}, relative {e:.1e}, g psi'(1)/G = {Dm / lm**2 * s.sol(1.0)[3] / g1:.12f}")
    print(f"  largest relative difference: {eC:.1e}")

    print("\nD) Sensitivity per wall: bvp central difference vs the formulas of Eq. (30)")
    eD = 0.0
    for (kap, Dm, lm, x) in [(2, .5, 2, [.1, .1, .05, .05]), (2, .5, 2, [.1, .02, .05, .3]), (2, 5, 2, [.3, 2, 1, .01])]:
        x = np.array(x, float); F = FourSlipSolution(kap, Dm, lm, *x).sensitivities(); fd = np.zeros(4)
        for j in range(4):
            h = 1e-4 * x[j]; e1 = x.copy(); e1[j] += h; e2 = x.copy(); e2[j] -= h
            fd[j] = (Gb(bvp_four_slip(kap, Dm, lm, *e1), kap, Dm, lm)[0] - Gb(bvp_four_slip(kap, Dm, lm, *e2), kap, Dm, lm)[0]) / (2 * h)
        rel = np.max(abs(fd - F) / abs(F)); eD = max(eD, rel)
        print(f"  kap={kap}, Dm={Dm}, lm={lm}, ls={x.tolist()}: FD={np.array2string(fd, precision=7)}, formula={np.array2string(F, precision=7)}, relative {rel:.1e}")
    print(f"  largest relative difference: {eD:.1e}")
    print(f"\nElapsed time {time.time() - t0:.1f} s")
