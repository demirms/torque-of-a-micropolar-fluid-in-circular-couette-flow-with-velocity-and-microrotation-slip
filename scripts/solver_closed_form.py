"""Closed-form solution of the micropolar annular Couette flow with velocity and microrotation slip: scaled Bessel basis, constants C1..C4, fields and torque; imported by most scripts.

Paper items: Eqs. (17)-(19), Eq. (20), Eq. (21), Sect. 3.1

Independent evaluation of the closed-form solution: velocity v(r), microrotation psi(r), shear stress T(r),
constants C1..C4 of the 4x4 linear system, torque invariant G(r) and torque G, and the pressure integral.
Equations used: the fields (17) and their derivatives, the rows of the linear system (18), the linear system (19),
the torque invariant (20) and the closed-form torque (21).

Numerical detail: exponentially scaled I_n(q r) and K_n(q r) (scipy.special.ive, kve) are used: the I terms are
normalised with e^{-q kappa} and the K terms with e^{+q}, so that no overflow occurs at large q. The scaled
constants are C2s = C2 e^{q kappa}, C3s = C3 e^{-q}. A high-precision (50 digits) reference version with mpmath
(solve_mp) measures the round-off error of the double-precision result.

If run directly, the script prints the constants for four values of the velocity slip length.

Run: python scripts/solver_closed_form.py
"""
import numpy as np
from scipy.special import ive, kve


def scaled_bessel_basis(r, q, kap):
    """Scaled Bessel basis: I0s, I1s, K0s, K1s (r array)."""
    r = np.asarray(r, dtype=float)
    x = q * r
    eI = np.exp(x - q * kap)          # I_n(x) = ive(n,x) e^{x}; scale with e^{-q kap}
    eK = np.exp(-(x - q))             # K_n(x) = kve(n,x) e^{-x}; scale with e^{+q}
    return ive(0, x) * eI, ive(1, x) * eI, kve(0, x) * eK, kve(1, x) * eK


class ClosedFormSolution:
    """Analytical solution, Eqs. (17)-(19).

    kap : radius ratio kappa (>1)
    Dm  : Delta_m = kappa_v/mu_v
    lm  : lambda_m
    ls1 : lambda_s1 (velocity slip)
    ls2 : lambda_s2 (microrotation slip); if None, Dm*ls1
    """

    def __init__(self, kap=2.0, Dm=0.5, lm=2.0, ls1=0.1, ls2=None):
        if ls2 is None:
            ls2 = Dm * ls1
        self.kap, self.Dm, self.lm, self.ls1, self.ls2 = kap, Dm, lm, ls1, ls2
        self.a = Dm / (1.0 + Dm)
        self.q = lm * np.sqrt((2.0 + Dm) / (1.0 + Dm))
        self.c0 = (1.0 + Dm) / (2.0 + Dm)
        self._solve()

    # row vectors (rows of the linear system, Eq. (18)), for the scaled constants
    def rows(self, r):
        q, a, c0, Dm = self.q, self.a, self.c0, self.Dm
        r = np.atleast_1d(np.asarray(r, dtype=float))
        I0, I1, K0, K1 = scaled_bessel_basis(r, q, self.kap)
        z = np.zeros_like(r)
        V = np.stack([c0 * r, a / q * I1, -a / q * K1, 1.0 / r], axis=-1)
        Vp = np.stack([c0 + z, a * (I0 - I1 / (q * r)), a * (K0 + K1 / (q * r)), -1.0 / r**2], axis=-1)
        P = np.stack([c0 + z, I0, K0, z], axis=-1)
        Pp = np.stack([z, q * I1, -q * K1, z], axis=-1)
        T = (1.0 + Dm) * Vp - V / r[:, None] - Dm * P
        return V, Vp, P, Pp, T

    def _solve(self):
        kap, ls1, ls2 = self.kap, self.ls1, self.ls2
        V1, Vp1, P1, Pp1, T1 = self.rows(1.0)
        Vk, Vpk, Pk, Ppk, Tk = self.rows(kap)
        M = np.vstack([V1[0] - ls1 * T1[0], Vk[0] + ls1 * Tk[0],
                       P1[0] - ls2 * Pp1[0], Pk[0] + ls2 * Ppk[0]])
        b = np.array([1.0, 0.0, 1.0, 0.0])
        self.M = M
        self.cond = np.linalg.cond(M)
        self.Cs = np.linalg.solve(M, b)                 # scaled constants
        q = self.q
        # actual constants (may overflow at large q; for reporting only)
        with np.errstate(over='ignore'):
            self.C = np.array([self.Cs[0], self.Cs[1] * np.exp(-q * kap),
                               self.Cs[2] * np.exp(q), self.Cs[3]])

    def v(self, r):   return self.rows(r)[0] @ self.Cs
    def dv(self, r):  return self.rows(r)[1] @ self.Cs
    def psi(self, r): return self.rows(r)[2] @ self.Cs
    def dpsi(self, r): return self.rows(r)[3] @ self.Cs
    def T(self, r):   return self.rows(r)[4] @ self.Cs

    def G_r(self, r):
        """Torque invariant, Eq. (20): r^2 T + (Dm/lm^2) r psi'  (must be constant for every r)."""
        r = np.atleast_1d(np.asarray(r, dtype=float))
        return r**2 * self.T(r) + self.Dm / self.lm**2 * r * self.dpsi(r)

    def G_closed(self):
        """Closed-form torque, Eq. (21): -(2+Dm) C4."""
        return -(2.0 + self.Dm) * self.Cs[3]


def pressure_integral(sol, r):
    """I(r) = int_1^r v^2(s)/s ds of the radial momentum balance (Gauss-Legendre, 64 points per interval)."""
    xg, wg = np.polynomial.legendre.leggauss(64)
    out = []
    for rr in np.atleast_1d(r):
        s = 0.5 * (rr - 1) * xg + 0.5 * (rr + 1)
        out.append(0.5 * (rr - 1) * np.sum(wg * sol.v(s)**2 / s))
    return np.array(out)


# ---------------- mpmath high-precision reference ----------------
def solve_mp(kap=2, Dm=0.5, lm=2, ls1=0.1, ls2=None, dps=50):
    """Solve the same linear system (Eq. (19)) with mpmath at dps digits.
    Returns: (list of C, functions v(r), psi(r), T(r), psi'(r))"""
    import mpmath as mp
    mp.mp.dps = dps
    kap, Dm, lm, ls1 = mp.mpf(kap), mp.mpf(Dm), mp.mpf(lm), mp.mpf(ls1)
    ls2 = Dm * ls1 if ls2 is None else mp.mpf(ls2)
    a = Dm / (1 + Dm); q = lm * mp.sqrt((2 + Dm) / (1 + Dm)); c0 = (1 + Dm) / (2 + Dm)

    def rows(r):
        r = mp.mpf(r); x = q * r
        I0, I1, K0, K1 = mp.besseli(0, x), mp.besseli(1, x), mp.besselk(0, x), mp.besselk(1, x)
        V = [c0 * r, a / q * I1, -a / q * K1, 1 / r]
        Vp = [c0, a * (I0 - I1 / x), a * (K0 + K1 / x), -1 / r**2]
        P = [c0, I0, K0, 0]
        Pp = [0, q * I1, -q * K1, 0]
        T = [(1 + Dm) * Vp[i] - V[i] / r - Dm * P[i] for i in range(4)]
        return V, Vp, P, Pp, T

    V1, Vp1, P1, Pp1, T1 = rows(1)
    Vk, Vpk, Pk, Ppk, Tk = rows(kap)
    M = mp.matrix([[V1[i] - ls1 * T1[i] for i in range(4)],
                   [Vk[i] + ls1 * Tk[i] for i in range(4)],
                   [P1[i] - ls2 * Pp1[i] for i in range(4)],
                   [Pk[i] + ls2 * Ppk[i] for i in range(4)]])
    C = mp.lu_solve(M, mp.matrix([1, 0, 1, 0]))
    vf = lambda r: sum(rows(r)[0][i] * C[i] for i in range(4))
    pf = lambda r: sum(rows(r)[2][i] * C[i] for i in range(4))
    Tf = lambda r: sum(rows(r)[4][i] * C[i] for i in range(4))
    dpf = lambda r: sum(rows(r)[3][i] * C[i] for i in range(4))
    return [C[i] for i in range(4)], vf, pf, Tf, dpf


if __name__ == "__main__":
    np.set_printoptions(precision=12)
    for ls1 in [0.0, 0.1, 0.5, 1.0]:
        s = ClosedFormSolution(2.0, 0.5, 2.0, ls1)
        print(f"ls1={ls1:4.2f}  q={s.q:.10f}  C={s.C}  G_closed={s.G_closed():.10f}  cond(M)={s.cond:.3e}")
