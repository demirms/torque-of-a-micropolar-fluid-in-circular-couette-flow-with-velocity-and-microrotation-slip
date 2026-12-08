"""Numerical check of the generalised wall condition (five conditions x eight parameter sets) with solve_bvp and Chebyshev collocation; also imported as a module.

Paper items: Sect. 2 (family of wall conditions chi, n), Sect. 3.3 (numerical verification), Sect. 4 (comparison of wall conditions)

Verification of the generalised microrotation wall condition (solver_wall_conditions) with two independent
numerical methods.
  (1) scipy.integrate.solve_bvp, tol = 1e-10, initial mesh of 11 nodes;
  (2) Chebyshev-Gauss-Lobatto collocation (cheb/bary of check_numerical_bvp_closed_form), N = 8...48.
The boundary conditions are written in the numerical solvers directly in terms of the fields:
  psi - n (v' + v/r) -/+ ls2 psi' = chi (* om2)   (the om row identity is NOT used).
Conditions: (a) chi=0,n=0 ; (b) chi=0,n=1/2 ; (b14) chi=0,n=1/4 ; (c) chi=1,n=0 ;
(o) objective family chi=1-2n, n=1/4. Parameter sets: base set, large lm, large Dm, om2 != 0 (for the comparison
with the published no-slip solution of Weng et al.), no slip.
In addition: the ls2 -> 0 limit (Robin -> Dirichlet) and the Dm -> 0 (Newtonian) limit for every condition.
Differences on an equally spaced grid of 2001 points; the torque, Eq. (20), at r = 1 and at kappa.
The functions bvp_genel, cheb_genel and G_from are imported by other check scripts.

Run: python scripts/check_numerical_bvp_wall_conditions.py
"""
import numpy as np
from scipy.integrate import solve_bvp
from solver_wall_conditions import WallConditionSolution
from check_numerical_bvp_closed_form import cheb, bary

KOS = {"a": (0.0, 0.0), "b": (0.0, 0.5), "b14": (0.0, 0.25), "c": (1.0, 0.0), "o14": (0.5, 0.25)}


def bvp_genel(kap, Dm, lm, ls1, ls2, chi, n, om2, tol=1e-10, n0=11):
    a = Dm / (1 + Dm)

    def f(r, y):
        v, dv, p, dp = y
        return np.vstack([dv, -dv / r + v / r**2 + a * dp,
                          dp, -dp / r - lm**2 * (dv + v / r) + 2 * lm**2 * p])

    T = lambda y, r: (1 + Dm) * y[1] - y[0] / r - Dm * y[2]
    om = lambda y, r: y[1] + y[0] / r

    def bc(ya, yb):
        return np.array([ya[0] - 1 - ls1 * T(ya, 1.0),
                         yb[0] - om2 * kap + ls1 * T(yb, kap),
                         ya[2] - n * om(ya, 1.0) - ls2 * ya[3] - chi,
                         yb[2] - n * om(yb, kap) + ls2 * yb[3] - chi * om2])

    r0 = np.linspace(1, kap, n0)
    y0 = np.vstack([(kap - r0) / (kap - 1), -np.ones_like(r0) / (kap - 1), 0 * r0, 0 * r0])
    s = solve_bvp(f, bc, r0, y0, tol=tol, bc_tol=tol * 1e-2, max_nodes=300000)
    assert s.status == 0, s.message
    return s


def cheb_genel(kap, Dm, lm, ls1, ls2, chi, n, om2, N):
    a = Dm / (1 + Dm)
    D, x = cheb(N)
    r = 1 + (x + 1) * (kap - 1) / 2          # r[0] = kap, r[N] = 1
    D1 = D * 2 / (kap - 1); D2 = D1 @ D1
    I = np.eye(N + 1); Rinv = np.diag(1 / r)
    A = np.block([[D2 + Rinv @ D1 - Rinv @ Rinv, -a * D1],
                  [lm**2 * (D1 + Rinv), D2 + Rinv @ D1 - 2 * lm**2 * I]])
    b = np.zeros(2 * (N + 1))
    Tv, Tp = (1 + Dm) * D1 - Rinv, -Dm * I
    Wv = D1 + Rinv                             # om = v' + v/r
    iK, i1 = 0, N
    A[iK, :] = np.hstack([I[iK] + ls1 * Tv[iK], ls1 * Tp[iK]]); b[iK] = om2 * kap
    A[i1, :] = np.hstack([I[i1] - ls1 * Tv[i1], -ls1 * Tp[i1]]); b[i1] = 1
    A[N + 1 + iK, :] = np.hstack([-n * Wv[iK], I[iK] + ls2 * D1[iK]]); b[N + 1 + iK] = chi * om2
    A[N + 1 + i1, :] = np.hstack([-n * Wv[i1], I[i1] - ls2 * D1[i1]]); b[N + 1 + i1] = chi
    u = np.linalg.solve(A, b)
    v, p = u[:N + 1], u[N + 1:]
    return r, x, v, p, D1 @ v, D1 @ p


def G_from(r, v, dv, p, dp, Dm, lm):
    return r**2 * ((1 + Dm) * dv - v / r - Dm * p) + Dm / lm**2 * r * dp


WALL_PARAMETER_SETS = [  # kap, Dm, lm, ls1, ls2, om2
    (2.0, 0.5, 2.0, 0.0, 0.0, 0.0),
    (2.0, 0.5, 2.0, 0.1, 0.05, 0.0),
    (2.0, 0.5, 2.0, 0.5, 0.05, 0.0),
    (2.0, 5.0, 2.0, 0.1, 0.5, 0.0),
    (2.0, 0.5, 10.0, 0.1, 0.05, 0.0),
    (1.25, 1.0, 3.0, 1.0, 1.0, 0.0),
    (1 / 0.8, 4 / 3, np.sqrt(32.0), 0.0, 0.0, 0.5),     # Weng: zeta=0.8, eta_v=0.4, eta_s=0.4, mu=0.5
    (1 / 0.7, 4 / 3, np.sqrt(98 / 9), 0.1, 0.05, -1.0),
]

if __name__ == "__main__":
    RGf = lambda kap: np.linspace(1.0, kap, 2001)
    print("A) Closed form (solver_wall_conditions) vs solve_bvp (tol 1e-10) and Chebyshev (N=32); max difference on the 2001-point grid")
    print(" cond.  kap    Dm    lm     ls1   ls2   om2 | bvp: max|dv|  max|dpsi|  | cheb: max|dv|  max|dpsi| | G_an          G_bvp(1)      G_bvp(kap)    G_ch(1)")
    emax = [0, 0, 0, 0]
    for (kap, Dm, lm, ls1, ls2, om2) in WALL_PARAMETER_SETS:
        RG = RGf(kap); xe = 2 * (RG - 1) / (kap - 1) - 1
        for name, (chi, n) in KOS.items():
            an = WallConditionSolution(kap, Dm, lm, ls1, ls2, chi, n, om2)
            sb = bvp_genel(kap, Dm, lm, ls1, ls2, chi, n, om2)
            yg = sb.sol(RG)
            e1, e2 = np.max(abs(yg[0] - an.v(RG))), np.max(abs(yg[2] - an.psi(RG)))
            r, x, v, p, dv, dp = cheb_genel(kap, Dm, lm, ls1, ls2, chi, n, om2, 32)
            e3, e4 = np.max(abs(bary(x, v, xe) - an.v(RG))), np.max(abs(bary(x, p, xe) - an.psi(RG)))
            for i, e in enumerate((e1, e2, e3, e4)):
                emax[i] = max(emax[i], e)
            Gb1 = G_from(1.0, *sb.sol(1.0), Dm, lm); GbK = G_from(kap, *sb.sol(kap), Dm, lm)
            Gc1 = G_from(r[-1], v[-1], dv[-1], p[-1], dp[-1], Dm, lm)
            print(f" {name:4s} {kap:5.3f} {Dm:5.3f} {lm:6.3f} {ls1:5.2f} {ls2:5.2f} {om2:5.2f} |   {e1:9.2e}  {e2:9.2e}  |   {e3:9.2e}  {e4:9.2e} | "
                  f"{an.G_closed():+.9f}  {Gb1:+.9f}  {GbK:+.9f}  {Gc1:+.9f}")
    print(f" LARGEST: bvp v {emax[0]:.2e}, psi {emax[1]:.2e}; cheb(N=32) v {emax[2]:.2e}, psi {emax[3]:.2e}")

    print("\nB) Chebyshev resolution independence (kap=2, Dm=0.5, lm=2, ls1=0.1, ls2=0.05): max difference and G(1)")
    print(" cond.   N   max|dv|    max|dpsi|   G_ch(1)")
    RG = RGf(2.0); xe = 2 * (RG - 1) - 1
    for cname in ["a", "b14", "c"]:
        chi, n = KOS[cname]
        an = WallConditionSolution(2.0, 0.5, 2.0, 0.1, 0.05, chi, n, 0.0)
        for N in [8, 12, 16, 24, 32, 48]:
            r, x, v, p, dv, dp = cheb_genel(2.0, 0.5, 2.0, 0.1, 0.05, chi, n, 0.0, N)
            print(f" {cname:4s} {N:4d}  {np.max(abs(bary(x, v, xe) - an.v(RG))):9.2e}  {np.max(abs(bary(x, p, xe) - an.psi(RG))):9.2e}  "
                  f"{G_from(r[-1], v[-1], dv[-1], p[-1], dp[-1], 0.5, 2.0):+.13f}  (closed form {an.G_closed():+.13f})")

    print("\nC) ls2 -> 0 limit: Robin solution -> Dirichlet (ls2 = 0) solution; max|dpsi| (kap=2, Dm=0.5, lm=2, ls1=0.1)")
    for name, (chi, n) in KOS.items():
        d0 = WallConditionSolution(2.0, 0.5, 2.0, 0.1, 0.0, chi, n)
        out = []
        for l2 in [1e-2, 1e-4, 1e-6]:
            d = WallConditionSolution(2.0, 0.5, 2.0, 0.1, l2, chi, n)
            out.append(f"ls2={l2:.0e}: {np.max(abs(d.psi(RG) - d0.psi(RG))):.2e}")
        print(f" {cname:4s} " + "   ".join(out) + f"   (psi(1) Dirichlet = {d0.psi(1.0)[0]:+.6f}, target chi + n om(1) = {chi + n * d0.om(1.0)[0]:+.6f})")

    print("\nD) Dm -> 0 (Newtonian) limit: max|v - v_Newton| / Dm for every condition  (kap=2, lm=2, ls1=0.2, ls2=0.05; om2 = 0 and 0.5)")
    for om2 in [0.0, 0.5]:
        k, l = 2.0, 0.2
        den = (k + 1) * (2 * k**2 * l + k**2 - 2 * k * l - k + 2 * l)
        A_ = (2 * k**3 * l * om2 + k**3 * om2 - k + 2 * l) / den; B_ = -k**3 * (om2 - 1) / den   # closed Newtonian torque of the wall-condition family
        vN = A_ * RG + B_ / RG
        for name, (chi, n) in KOS.items():
            out = []
            for Dm in [1e-3, 1e-6, 1e-9]:
                s = WallConditionSolution(2.0, Dm, 2.0, l, 0.05, chi, n, om2)
                out.append(f"Dm={Dm:.0e}: {np.max(abs(s.v(RG) - vN)):.2e} (/Dm {np.max(abs(s.v(RG) - vN)) / Dm:.3f})")
            print(f" om2={om2:3.1f} {cname:4s} " + "  ".join(out) + f"   G(Dm=1e-9)={WallConditionSolution(2.0, 1e-9, 2.0, l, 0.05, chi, n, om2).G_closed():+.9f}  G_N=-2B={-2 * B_:+.9f}")

    print("\nE) condition n = 1/2: C2 = C3 = 0 and G = (1+Dm/2) G_Newton(ls1 (1+Dm/2))  (kap=2)")
    for (Dm, lm, ls1, ls2) in [(0.5, 2.0, 0.0, 0.0), (0.5, 2.0, 0.1, 0.05), (5.0, 10.0, 0.3, 2.0)]:
        s = WallConditionSolution(2.0, Dm, lm, ls1, ls2, 0.0, 0.5)
        le = ls1 * (1 + Dm / 2); k = 2.0
        GN = -2 * k**3 / ((k + 1) * (k * (k - 1) + 2 * le * (k**2 - k + 1)))
        print(f" Dm={Dm}, lm={lm}, ls1={ls1}, ls2={ls2}: |C2|,|C3| = {abs(s.Cs[1]):.1e}, {abs(s.Cs[2]):.1e};  G = {s.G_closed():+.12f}; "
              f"(1+Dm/2) G_N = {(1 + Dm / 2) * GN:+.12f};  psi range = [{s.psi(RG).min():+.10f}, {s.psi(RG).max():+.10f}]")

    print("\nF) Rigid-rotation test (om2 = 1, kap=2, Dm=0.5, lm=2, ls1=0.1, ls2=0.05): max|v - r|, max|psi - 1|, G")
    for name, (chi, n) in KOS.items():
        s = WallConditionSolution(2.0, 0.5, 2.0, 0.1, 0.05, chi, n, 1.0)
        print(f" {cname:4s} (chi={chi}, n={n}, 1-chi-2n={1 - chi - 2 * n:+.2f}): max|v-r| = {np.max(abs(s.v(RG) - RG)):.2e}, "
              f"max|psi-1| = {np.max(abs(s.psi(RG) - 1)):.2e}, G = {s.G_closed():+.3e}")
