"""Numerical check of the perfect-slip limits and of the torque map; slip sensitivities (30) against central finite differences (9.3e-9).

Paper items: Eqs. (22)-(24), Eq. (30), Sect. 3.3, Conclusion 1

Check of the closed-form limits (Eqs. (22) and (24), limit (iii)) and of the torque map with two independent
numerical methods:
  (1) scipy.integrate.solve_bvp (tol 1e-10), (2) Chebyshev-Gauss-Lobatto collocation.
The boundary conditions are written in the numerical solvers in terms of the fields (the row identities are not used).
  A) Limit (i) ls1 = oo: T(1) = T(kap) = 0 as direct BC; G = r^2 T + g r psi' (r = 1, kap)
     vs G_i = -g kap/[(1+kap) ls2 + L_q] (recoded with numpy/scipy, independent of solver_four_slip_lengths).
  B) Limit (ii) ls2 = oo: psi'(1) = psi'(kap) = 0; G vs G_ii; check that psi = const = omega/2.
  C) Limit (iii): ls1 = L, ls2 = rho L, L = 1e2, 1e3, 1e4: L*G -> G1 = -Y1Y2/(Y1+Y2), O(1/L) convergence;
     max|v - c r|, max|psi - c|.
  D) Sensitivities: central difference (bvp tol 1e-10, h = 1e-4 relative) vs T(1)^2 + kap T(kap)^2 and
     g[psi'(1)^2 + kap psi'(kap)^2]; one-sided difference at ls = 0 (small-slip expansion).
  E) Map samples: 40 random (kap, Dm, lm, ls1, ls2) (log-uniform, seed 20260930) - vectorised grid solver
     (solver_slip_grid.solve_grid) vs bvp and Chebyshev N = 40: G, v(1), psi(1).
  F) Independence of the Chebyshev resolution (N = 12, 16, 24, 32, 48) at three difficult points.
The line "largest relative difference" of part D is the maximum of the relative differences of the sensitivities.
The functions G_i_np, G_ii_np and f_ode are imported by other scripts.

Run: python scripts/check_numerical_limits_and_sensitivities.py
"""
import time
import numpy as np
from scipy.integrate import solve_bvp
from scipy.special import iv, kv
from check_numerical_bvp_closed_form import cheb
from check_numerical_bvp_wall_conditions import bvp_genel, cheb_genel, G_from
from solver_slip_grid import solve_grid

t0 = time.time()


def G_i_np(kap, Dm, lm, ls2):
    q = lm * np.sqrt((2 + Dm) / (1 + Dm)); g = Dm / lm**2; x, y = q, q * kap
    Dl = iv(1, x) * kv(1, y) - iv(1, y) * kv(1, x)
    E = (kap * kv(1, y) - kv(1, x)) * (iv(0, x) - iv(0, y)) + (kap * iv(1, y) - iv(1, x)) * (kv(0, x) - kv(0, y))
    Lq = -E / (q * Dl)
    return -g * kap / ((1 + kap) * ls2 + Lq), Lq


def G_ii_np(kap, Dm, ls1):
    return -(2 + Dm) * kap**3 / ((kap + 1) * (kap * (kap - 1) + (2 + Dm) * ls1 * (kap**2 - kap + 1)))


def G1_np(kap, Dm, lm, rho):
    g = Dm / lm**2; Y1 = 1 + g / rho; Y2 = kap**3 + g * kap / rho
    return -Y1 * Y2 / (Y1 + Y2), Y1 / (Y1 + Y2)


def f_ode(Dm, lm):
    a = Dm / (1 + Dm)
    return lambda r, y: np.vstack([y[1], -y[1] / r + y[0] / r**2 + a * y[3],
                                   y[3], -y[3] / r - lm**2 * (y[1] + y[0] / r) + 2 * lm**2 * y[2]])


def bvp_limit(kap, Dm, lm, kind, ls, tol=1e-10):
    """type 'i': T(1)=T(kap)=0, psi Robin (ls = ls2); type 'ii': psi'(1)=psi'(kap)=0, v Robin (ls = ls1)."""
    T = lambda y, r: (1 + Dm) * y[1] - y[0] / r - Dm * y[2]
    if kind == "i":
        bc = lambda ya, yb: np.array([T(ya, 1.0), T(yb, kap), ya[2] - 1 - ls * ya[3], yb[2] + ls * yb[3]])
    else:
        bc = lambda ya, yb: np.array([ya[0] - 1 - ls * T(ya, 1.0), yb[0] + ls * T(yb, kap), ya[3], yb[3]])
    r0 = np.linspace(1, kap, 11)
    y0 = np.vstack([(kap - r0) / (kap - 1), -np.ones_like(r0) / (kap - 1), 0.5 + 0 * r0, 0 * r0])
    s = solve_bvp(f_ode(Dm, lm), bc, r0, y0, tol=tol, bc_tol=tol * 1e-2, max_nodes=300000)
    assert s.status == 0, s.message
    return s


def cheb_limit(kap, Dm, lm, kind, ls, N=40):
    a = Dm / (1 + Dm)
    D, x = cheb(N)
    r = 1 + (x + 1) * (kap - 1) / 2
    D1 = D * 2 / (kap - 1); D2 = D1 @ D1
    I = np.eye(N + 1); Rinv = np.diag(1 / r); Z = np.zeros_like(I)
    A = np.block([[D2 + Rinv @ D1 - Rinv @ Rinv, -a * D1], [lm**2 * (D1 + Rinv), D2 + Rinv @ D1 - 2 * lm**2 * I]])
    b = np.zeros(2 * (N + 1))
    Tv, Tp = (1 + Dm) * D1 - Rinv, -Dm * I
    iK, i1 = 0, N
    if kind == "i":
        A[iK] = np.hstack([Tv[iK], Tp[iK]]); A[i1] = np.hstack([Tv[i1], Tp[i1]])
        A[N + 1 + iK] = np.hstack([Z[iK], I[iK] + ls * D1[iK]]); b[N + 1 + iK] = 0
        A[N + 1 + i1] = np.hstack([Z[i1], I[i1] - ls * D1[i1]]); b[N + 1 + i1] = 1
    else:
        A[iK] = np.hstack([I[iK] + ls * Tv[iK], ls * Tp[iK]]); A[i1] = np.hstack([I[i1] - ls * Tv[i1], -ls * Tp[i1]]); b[i1] = 1
        A[N + 1 + iK] = np.hstack([Z[iK], D1[iK]]); A[N + 1 + i1] = np.hstack([Z[i1], D1[i1]])
    u = np.linalg.solve(A, b)
    v, p = u[:N + 1], u[N + 1:]
    return r, v, p, D1 @ v, D1 @ p


def Gb(s, kap, Dm, lm):
    y1, yk = s.sol(1.0), s.sol(kap)
    return (G_from(1.0, y1[0], y1[1], y1[2], y1[3], Dm, lm), G_from(kap, yk[0], yk[1], yk[2], yk[3], Dm, lm))


if __name__ == "__main__":
    print("A) Limit (i) ls1 = oo (T = 0 at both walls): bvp tol 1e-10 and Chebyshev N=40 vs closed form")
    print("  kap   Dm    lm     ls2   |  G_i(formula)      G_bvp(1)          G_bvp(kap)        G_cheb(1)         | max relative | couple-stress share at r=1 (bvp)")
    e_A = 0
    for (kap, Dm, lm, l2) in [(2, .5, 2, 0.0), (2, .5, 2, .05), (2, .5, 2, 1.0), (2, 5, 2, .05), (2, .5, 10, .05), (2, .5, .5, .05), (1.25, 1, 10, 1), (4, 2, .5, .01)]:
        Gf, Lq = G_i_np(kap, Dm, lm, l2)
        s = bvp_limit(kap, Dm, lm, "i", l2); g1, gk = Gb(s, kap, Dm, lm)
        r, v, p, dv, dp = cheb_limit(kap, Dm, lm, "i", l2)
        gc = G_from(r[-1], v[-1], dv[-1], p[-1], dp[-1], Dm, lm)
        y1 = s.sol(1.0); T1 = (1 + Dm) * y1[1] - y1[0] - Dm * y1[2]
        err = max(abs(g1 - Gf), abs(gk - Gf), abs(gc - Gf)) / abs(Gf); e_A = max(e_A, err)
        print(f"  {kap:4.2f} {Dm:4.2f} {lm:5.2f} {l2:6.3f} | {Gf:+.12f} {g1:+.12f} {gk:+.12f} {gc:+.12f} | {err:.1e} | T(1)={T1:+.1e}, g psi'(1)/G = {Dm / lm**2 * y1[3] / g1:.12f}")
    print(f"  maximum relative difference, limit (i): {e_A:.1e}")

    print("\nB) Limit (ii) ls2 = oo (psi' = 0 at both walls): bvp and Chebyshev vs G_ii; psi - omega/2")
    print("  kap   Dm    lm     ls1   |  G_ii(formula)      G_bvp(1)          G_cheb(1)         | max relative | max|psi - om/2| (bvp, 401 points)")
    e_B = 0
    for (kap, Dm, lm, l1) in [(2, .5, 2, 0.0), (2, .5, 2, .1), (2, .5, 2, 1.0), (2, 5, 2, .1), (2, .5, 10, .1), (1.25, 1, 10, 1), (4, 2, .5, .01)]:
        Gf = G_ii_np(kap, Dm, l1)
        s = bvp_limit(kap, Dm, lm, "ii", l1); g1, gk = Gb(s, kap, Dm, lm)
        r, v, p, dv, dp = cheb_limit(kap, Dm, lm, "ii", l1)
        gc = G_from(r[-1], v[-1], dv[-1], p[-1], dp[-1], Dm, lm)
        rr = np.linspace(1, kap, 401); y = s.sol(rr)
        dev = np.max(abs(y[2] - 0.5 * (y[1] + y[0] / rr)))
        err = max(abs(g1 - Gf), abs(gk - Gf), abs(gc - Gf)) / abs(Gf); e_B = max(e_B, err)
        print(f"  {kap:4.2f} {Dm:4.2f} {lm:5.2f} {l1:6.3f} | {Gf:+.12f} {g1:+.12f} {gc:+.12f} | {err:.1e} | {dev:.1e}")
    print(f"  maximum relative difference, limit (ii): {e_B:.1e}")

    print("\nC) Limit (iii) ls1 = L, ls2 = rho L (bvp, general wall conditions): L*G -> G1, v -> c r, psi -> c")
    for (kap, Dm, lm, rho) in [(2, .5, 2, .5), (2, .5, 2, .05), (2, .5, 2, 5.0), (1.25, 5, 10, 1.0)]:
        G1, c = G1_np(kap, Dm, lm, rho)
        out = []
        for L in [1e2, 1e3, 1e4]:
            s = bvp_genel(kap, Dm, lm, L, rho * L, 1.0, 0.0, 0.0)
            g1, gk = Gb(s, kap, Dm, lm)
            rr = np.linspace(1, kap, 401); y = s.sol(rr)
            out.append((L, L * g1, abs(L * g1 - G1) / abs(G1), np.max(abs(y[0] - c * rr)), np.max(abs(y[2] - c))))
        print(f"  kap={kap}, Dm={Dm}, lm={lm}, rho={rho}: G1={G1:+.8f}, c={c:.8f}")
        for (L, LG, e, dv_, dp_) in out:
            print(f"     L={L:7.0e}: L*G={LG:+.8f}  relative {e:.2e}  max|v-cr|={dv_:.2e}  max|psi-c|={dp_:.2e}")

    print("\nD) Sensitivities: bvp central difference vs the formulas of Eq. (30)")
    print("  kap  Dm   lm   ls1    ls2   | dG/dls1 (FD)     T1^2+kT_k^2      relative  | dG/dls2 (FD)     g(p1'^2+k pk'^2)  relative")
    e_D = 0
    for (kap, Dm, lm, l1, l2) in [(2, .5, 2, 0, 0), (2, .5, 2, .1, .05), (2, .5, 2, 1, .05), (2, 5, 2, .1, 1), (2, .5, 10, 10, .01), (1.25, 1, .5, .3, 3)]:
        g = Dm / lm**2
        def G_(a_, b_):
            s = bvp_genel(kap, Dm, lm, a_, b_, 1.0, 0.0, 0.0, tol=1e-10); return Gb(s, kap, Dm, lm)[0], s
        G0, s0 = G_(l1, l2)
        y1, yk = s0.sol(1.0), s0.sol(kap)
        T1 = (1 + Dm) * y1[1] - y1[0] - Dm * y1[2]; Tk = (1 + Dm) * yk[1] - yk[0] / kap - Dm * yk[2]
        F1 = T1**2 + kap * Tk**2; F2 = g * (y1[3]**2 + kap * yk[3]**2)
        h1 = 1e-4 * max(l1, 1e-2); h2 = 1e-4 * max(l2, 1e-2)
        if l1 == 0:
            d1 = (-3 * G0 + 4 * G_(h1, l2)[0] - G_(2 * h1, l2)[0]) / (2 * h1)
        else:
            d1 = (G_(l1 + h1, l2)[0] - G_(l1 - h1, l2)[0]) / (2 * h1)
        if l2 == 0:
            d2 = (-3 * G0 + 4 * G_(l1, h2)[0] - G_(l1, 2 * h2)[0]) / (2 * h2)
        else:
            d2 = (G_(l1, l2 + h2)[0] - G_(l1, l2 - h2)[0]) / (2 * h2)
        e1, e2 = abs(d1 - F1) / abs(F1), abs(d2 - F2) / abs(F2); e_D = max(e_D, e1, e2)
        print(f"  {kap:4.2f} {Dm:4.2f} {lm:4.1f} {l1:5.2f} {l2:5.2f} | {d1:+.9e} {F1:+.9e} {e1:.1e} | {d2:+.9e} {F2:+.9e} {e2:.1e}")
    print(f"  largest relative difference (finite-difference truncation error included): {e_D:.1e}")

    print("\nE) Map samples: 40 random points, vectorised grid solver (closed form) vs bvp (tol 1e-10) and Chebyshev N=40")
    rng = np.random.default_rng(20260930)
    eG = ev = ep = 0; eGc = evc = epc = 0
    for k in range(40):
        kap = float(rng.choice([1.25, 2.0, 4.0])); Dm = 10**rng.uniform(-2, 1); lm = 10**rng.uniform(-0.5, 1.3)
        l1 = 10**rng.uniform(-3, 2); l2 = 10**rng.uniform(-3, 2)
        R = solve_grid(kap, Dm, lm, np.array([l1]), np.array([l2]))[0]
        s = bvp_genel(kap, Dm, lm, l1, l2, 1.0, 0.0, 0.0)
        g1, _ = Gb(s, kap, Dm, lm); y1 = s.sol(1.0)
        r, x, v, p, dv, dp = cheb_genel(kap, Dm, lm, l1, l2, 1.0, 0.0, 0.0, 40)
        gc = G_from(r[-1], v[-1], dv[-1], p[-1], dp[-1], Dm, lm)
        eG = max(eG, abs(g1 - R["G"][0]) / abs(R["G"][0])); ev = max(ev, abs(y1[0] - R["v1"][0])); ep = max(ep, abs(y1[2] - R["psi1"][0]))
        eGc = max(eGc, abs(gc - R["G"][0]) / abs(R["G"][0])); evc = max(evc, abs(v[-1] - R["v1"][0])); epc = max(epc, abs(p[-1] - R["psi1"][0]))
        if k < 8:
            print(f"  #{k}: kap={kap}, Dm={Dm:.4f}, lm={lm:.4f}, ls1={l1:.4g}, ls2={l2:.4g}: G(grid)={R['G'][0]:+.10f}, G(bvp)={g1:+.10f}, G(cheb)={gc:+.10f}")
    print(f"  40 points: bvp  max relative|dG| = {eG:.1e}, max|dv(1)| = {ev:.1e}, max|dpsi(1)| = {ep:.1e}")
    print(f"            cheb max relative|dG| = {eGc:.1e}, max|dv(1)| = {evc:.1e}, max|dpsi(1)| = {epc:.1e}")

    print("\nF) Chebyshev resolution independence (G, relative difference from the grid solver)")
    for (kap, Dm, lm, l1, l2) in [(2, .5, 2, 100, 1e-3), (2, 5, 20, 1e-3, 100), (4, 10, 20, 1, 1)]:
        R = solve_grid(kap, Dm, lm, np.array([l1]), np.array([l2]))[0]
        row = []
        for N in [12, 16, 24, 32, 48]:
            r, x, v, p, dv, dp = cheb_genel(kap, Dm, lm, l1, l2, 1.0, 0.0, 0.0, N)
            gc = G_from(r[-1], v[-1], dv[-1], p[-1], dp[-1], Dm, lm)
            row.append(f"N={N}: {abs(gc - R['G'][0]) / abs(R['G'][0]):.1e}")
        print(f"  kap={kap}, Dm={Dm}, lm={lm}, ls1={l1}, ls2={l2} (G={R['G'][0]:+.8f}): " + ", ".join(row))
    print(f"\nElapsed time {time.time() - t0:.1f} s")
