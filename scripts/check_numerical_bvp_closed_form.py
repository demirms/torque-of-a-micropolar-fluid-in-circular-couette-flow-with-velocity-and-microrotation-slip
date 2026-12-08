"""Solves the field equations (13) with the slip conditions (15) by scipy solve_bvp (tolerance 1e-10) and by Chebyshev-Gauss-Lobatto collocation and compares them with the closed form; also imported as a module.

Paper items: Eqs. (13), (15), (21), Sect. 3.3 (verification against two numerical solutions)

The field equations (13) (written as a first-order system) with the slip conditions (15) are solved with two
independent numerical methods:
  (1) scipy.integrate.solve_bvp (4th-order collocation, residual control),
      tol = 1e-8 and 1e-10; initial mesh of 11 nodes;
  (2) Chebyshev-Gauss-Lobatto spectral collocation (N = 6 ... 64).
The differences from the analytical solution (solver_closed_form.ClosedFormSolution) and from the 50-digit mpmath
reference (solver_closed_form.solve_mp) are computed on an equally spaced grid of 2001 points. The torque,
Eq. (20), is computed from the numerical fields at r = 1, 1.5 and kappa. The functions bvp_vpsi, cheb, bary,
cheb_vpsi and G_from are imported by other check scripts.

Run: python scripts/check_numerical_bvp_closed_form.py
"""
import numpy as np
from scipy.integrate import solve_bvp
from solver_closed_form import ClosedFormSolution, solve_mp
import mpmath as mp

KAP, DM, LM = 2.0, 0.5, 2.0
RG = np.linspace(1.0, KAP, 2001)


# ---------------- (1) solve_bvp ----------------
def bvp_vpsi(kap, Dm, lm, ls1, ls2, tol, n0=11):
    a = Dm / (1 + Dm)

    def f(r, y):
        v, dv, p, dp = y
        return np.vstack([dv, -dv / r + v / r**2 + a * dp,
                          dp, -dp / r - lm**2 * (dv + v / r) + 2 * lm**2 * p])

    def T(y, r):
        return (1 + Dm) * y[1] - y[0] / r - Dm * y[2]

    def bc(ya, yb):
        return np.array([ya[0] - 1 - ls1 * T(ya, 1.0),
                         yb[0] + ls1 * T(yb, kap),
                         ya[2] - 1 - ls2 * ya[3],
                         yb[2] + ls2 * yb[3]])

    r0 = np.linspace(1, kap, n0)
    y0 = np.vstack([(kap - r0) / (kap - 1), -np.ones_like(r0) / (kap - 1),
                    (kap - r0) / (kap - 1), -np.ones_like(r0) / (kap - 1)])
    s = solve_bvp(f, bc, r0, y0, tol=tol, bc_tol=tol * 1e-2, max_nodes=200000)
    assert s.status == 0, s.message
    return s


# ---------------- (2) Chebyshev collocation ----------------
def cheb(N):
    """Trefethen cheb: D and x on [-1,1] (x_0 = 1)."""
    x = np.cos(np.pi * np.arange(N + 1) / N)
    c = np.hstack([2, np.ones(N - 1), 2]) * (-1) ** np.arange(N + 1)
    X = np.tile(x, (N + 1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1 / c) / (dX + np.eye(N + 1))
    D -= np.diag(D.sum(axis=1))
    return D, x


def bary(xn, fn, xe):
    """Barycentric interpolation for Chebyshev-Lobatto nodes."""
    N = len(xn) - 1
    w = (-1.0) ** np.arange(N + 1); w[0] *= 0.5; w[-1] *= 0.5
    out = np.empty_like(xe)
    for i, xx in enumerate(xe):
        dx = xx - xn
        j = np.where(np.abs(dx) < 1e-15)[0]
        if j.size:
            out[i] = fn[j[0]]
        else:
            t = w / dx
            out[i] = np.dot(t, fn) / t.sum()
    return out


def cheb_vpsi(kap, Dm, lm, ls1, ls2, N):
    a = Dm / (1 + Dm)
    D, x = cheb(N)
    r = 1 + (x + 1) * (kap - 1) / 2          # r[0] = kap, r[N] = 1
    D1 = D * 2 / (kap - 1); D2 = D1 @ D1
    I = np.eye(N + 1); Rinv = np.diag(1 / r)
    Z = np.zeros((N + 1, N + 1))
    # Eq. (13), first equation: v'' + v'/r - v/r^2 - a psi' = 0 ; second equation: psi'' + psi'/r + lm^2 (v' + v/r) - 2 lm^2 psi = 0
    A11 = D2 + Rinv @ D1 - Rinv @ Rinv; A12 = -a * D1
    A21 = lm**2 * (D1 + Rinv); A22 = D2 + Rinv @ D1 - 2 * lm**2 * I
    A = np.block([[A11, A12], [A21, A22]]); b = np.zeros(2 * (N + 1))
    # T row (v, psi blocks)
    Tv = (1 + Dm) * D1 - Rinv; Tp = -Dm * I
    iK, i1 = 0, N
    # v rows: kap (0) and 1 (N)
    A[iK, :] = np.hstack([I[iK] + ls1 * Tv[iK], ls1 * Tp[iK]]); b[iK] = 0
    A[i1, :] = np.hstack([I[i1] - ls1 * Tv[i1], -ls1 * Tp[i1]]); b[i1] = 1
    # psi rows
    A[N + 1 + iK, :] = np.hstack([Z[iK], I[iK] + ls2 * D1[iK]]); b[N + 1 + iK] = 0
    A[N + 1 + i1, :] = np.hstack([Z[i1], I[i1] - ls2 * D1[i1]]); b[N + 1 + i1] = 1
    u = np.linalg.solve(A, b)
    v, p = u[:N + 1], u[N + 1:]
    return r, x, v, p, D1 @ v, D1 @ p


def G_from(r, v, dv, p, dp, Dm, lm):
    T = (1 + Dm) * dv - v / r - Dm * p
    return r**2 * T + Dm / lm**2 * r * dp


if __name__ == "__main__":
    print(f"Parameters: kappa={KAP}, Dm={DM}, lm={LM}, ls2 = Dm*ls1; evaluation grid of {RG.size} points\n")

    # ---- analytical (double) vs mpmath 50 digits ----
    print("A) Closed form in double precision vs mpmath (50 digits), at 41 points")
    rr = np.linspace(1, KAP, 41)
    for ls1 in [0.0, 0.1, 0.5, 1.0]:
        s = ClosedFormSolution(KAP, DM, LM, ls1)
        C, vf, pf, Tf, dpf = solve_mp(KAP, DM, LM, ls1)
        ev = max(abs(float(vf(mp.mpf(str(x)))) - s.v(x)[0]) for x in rr)
        ep = max(abs(float(pf(mp.mpf(str(x)))) - s.psi(x)[0]) for x in rr)
        Gmp = -(2 + mp.mpf(DM)) * C[3]
        print(f"  ls1={ls1:4.2f}: max|dv|={ev:.1e}  max|dpsi|={ep:.1e}  G(mp)={mp.nstr(Gmp, 15)}  G(double)={s.G_closed():.15f}")

    # ---- verification table: solve_bvp ----
    for tol in [1e-8, 1e-10]:
        print(f"\nB) solve_bvp tol={tol:g} (initial mesh of 11 nodes): verification table")
        print("  ls1   nodes  max|v_an-v_num|(grid)   max|psi_an-psi_num|(grid)    max|dv|(nodes) max|dpsi|(nodes)  G_num(1)      G_num(1.5)    G_num(kap)    G_closed")
        for ls1 in [0.0, 0.1, 0.5, 1.0]:
            an = ClosedFormSolution(KAP, DM, LM, ls1)
            sb = bvp_vpsi(KAP, DM, LM, ls1, DM * ls1, tol)
            yg = sb.sol(RG)
            ev, ep = np.max(abs(yg[0] - an.v(RG))), np.max(abs(yg[2] - an.psi(RG)))
            evn, epn = np.max(abs(sb.y[0] - an.v(sb.x))), np.max(abs(sb.y[2] - an.psi(sb.x)))
            Gs = [G_from(rq, *sb.sol(rq), DM, LM) for rq in (1.0, 1.5, KAP)]
            print(f"  {ls1:4.2f}  {sb.x.size:5d}  {ev:10.2e}              {ep:10.2e}                   {evn:9.2e}     {epn:9.2e}     "
                  f"{Gs[0]:.7f}  {Gs[1]:.7f}  {Gs[2]:.7f}  {an.G_closed():.7f}")

    # ---- Chebyshev convergence ----
    print("\nC) Chebyshev collocation: resolution independence (ls1 = 0.1) and N = 32 for all ls1")
    print("  N    max|v_an-v_ch|  max|psi_an-psi_ch|  G_ch(1)            G_ch(kap)          |G_ch(1)-G_closed|")
    an = ClosedFormSolution(KAP, DM, LM, 0.1)
    for N in [6, 8, 12, 16, 24, 32, 48, 64]:
        r, x, v, p, dv, dp = cheb_vpsi(KAP, DM, LM, 0.1, 0.05, N)
        xe = 2 * (RG - 1) / (KAP - 1) - 1
        ev = np.max(abs(bary(x, v, xe) - an.v(RG))); ep = np.max(abs(bary(x, p, xe) - an.psi(RG)))
        G1 = G_from(r[-1], v[-1], dv[-1], p[-1], dp[-1], DM, LM); GK = G_from(r[0], v[0], dv[0], p[0], dp[0], DM, LM)
        print(f"  {N:3d}  {ev:10.2e}      {ep:10.2e}          {G1:.14f}  {GK:.14f}  {abs(G1 - an.G_closed()):.1e}")
    print("\n  ls1   max|v_an-v_ch|  max|psi_an-psi_ch|  (N=32)")
    for ls1 in [0.0, 0.1, 0.5, 1.0]:
        an = ClosedFormSolution(KAP, DM, LM, ls1)
        r, x, v, p, dv, dp = cheb_vpsi(KAP, DM, LM, ls1, DM * ls1, 32)
        xe = 2 * (RG - 1) / (KAP - 1) - 1
        print(f"  {ls1:4.2f}  {np.max(abs(bary(x, v, xe) - an.v(RG))):10.2e}      {np.max(abs(bary(x, p, xe) - an.psi(RG))):10.2e}")

    # ---- Newtonian limit: Dm = 1e-9, ls1 = 0.2 ----
    print("\nD) Newtonian limit: Dm = 1e-9, ls1 = 0.2, ls2 = Dm*ls1 ; comparison with the Newtonian closed form")
    k, l = KAP, 0.2
    M = np.array([[1, 1 + 2 * l], [k, 1 / k - 2 * l / k**2]]); A_, B_ = np.linalg.solve(M, [1, 0])
    vN = A_ * RG + B_ / RG
    an = ClosedFormSolution(KAP, 1e-9, LM, l)
    sb8 = bvp_vpsi(KAP, 1e-9, LM, l, 1e-9 * l, 1e-8)
    sb10 = bvp_vpsi(KAP, 1e-9, LM, l, 1e-9 * l, 1e-10)
    r, x, v, p, dv, dp = cheb_vpsi(KAP, 1e-9, LM, l, 1e-9 * l, 32)
    xe = 2 * (RG - 1) / (KAP - 1) - 1
    print(f"  A={A_:.12f}  B={B_:.12f}")
    print(f"  max|v_closed(Dm=1e-9) - v_Newton| = {np.max(abs(an.v(RG) - vN)):.2e}")
    print(f"  max|v_bvp(tol=1e-8)     - v_Newton| = {np.max(abs(sb8.sol(RG)[0] - vN)):.2e} (grid), {np.max(abs(sb8.y[0] - (A_*sb8.x + B_/sb8.x))):.2e} (nodes)")
    print(f"  max|v_bvp(tol=1e-10)    - v_Newton| = {np.max(abs(sb10.sol(RG)[0] - vN)):.2e} (grid)")
    print(f"  max|v_cheb(N=32)        - v_Newton| = {np.max(abs(bary(x, v, xe) - vN)):.2e}")
