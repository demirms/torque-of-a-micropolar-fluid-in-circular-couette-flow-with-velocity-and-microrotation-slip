"""Closed-form solver for the generalised microrotation wall condition psi_w = chi Omega_w + n omega (wall rotation, zero microrotation, spin) with an optionally rotating outer cylinder; imported module.

Paper items: Eq. (19), Sect. 2 (family of wall conditions chi, n), Sect. 4 (comparison of wall conditions)

Generalised closed-form solution for the microrotation wall condition in a single formulation. The Bessel
structure of the solution (I0, I1, K0, K1; 4x4 linear system for C1..C4, Eq. (19)) is kept; only the microrotation
rows change. The scaled Bessel basis (scaled_bessel_basis) is imported from solver_closed_form.

General wall condition (dimensional; n_k is the unit normal from the wall into the fluid):
        beta2 [ psi - psi_w ] = n_k m_kz ,   psi_w = chi * Omega_w + n * (curl v)_z |_w
        chi, n : condition parameters
          (a) psi_w = 0                    : chi = 0, n = 0   (zero wall microrotation)
          (b) spin (kinematic) condition   : chi = 0, 0 <= n <= 1/2 ; n = 1/2 => psi_w = (1/2) curl v
          (c) wall angular velocity        : chi = 1, n = 0   (condition of the paper)
          (o) objective (frame-independent) family: chi = 1 - 2n  (between (c) at n = 0 and (b, n = 1/2))
Dimensionless (r = r/R, v = v/(Omega R), psi = psi/Omega, om = (1/r) d(r v)/dr):
        r = 1     : psi - n om - ls2 psi' = chi
        r = kappa : psi - n om + ls2 psi' = chi * om2
        velocity  : v(1) - ls1 T(1) = 1 ,  v(kappa) + ls1 T(kappa) = om2 * kappa
        om2 = Omega_2/Omega_1 (angular-velocity ratio of the outer cylinder; 0 in the paper). It is used for the
        comparison with the published no-slip solution of Weng et al. (2009).
Torque: G = -(2+Dm) C4 (invariant independent of the boundary condition; shown symbolically in
check_symbolic_wall_condition.py).

Run: python scripts/solver_wall_conditions.py   (prints example constants; also used as a module)
"""
import numpy as np
from solver_closed_form import scaled_bessel_basis

WALL_CONDITIONS = {            # name: (chi, n)
    "a": (0.0, 0.0),
    "b": (0.0, 0.5),
    "b14": (0.0, 0.25),
    "c": (1.0, 0.0),
}


class WallConditionSolution:
    """Analytical solution with the generalised wall condition.

    kap, Dm, lm, ls1 : radius ratio, Delta_m, lambda_m, velocity slip length
    ls2  : microrotation slip length; if None, Dm*ls1
    chi, n : wall microrotation psi_w = chi*Omega_w + n*om
    om2  : angular-velocity ratio of the outer cylinder (default 0)
    """

    def __init__(self, kap=2.0, Dm=0.5, lm=2.0, ls1=0.1, ls2=None, chi=1.0, n=0.0, om2=0.0):
        if ls2 is None:
            ls2 = Dm * ls1
        self.kap, self.Dm, self.lm, self.ls1, self.ls2 = kap, Dm, lm, ls1, ls2
        self.chi, self.n, self.om2 = chi, n, om2
        self.a = Dm / (1.0 + Dm)
        self.q = lm * np.sqrt((2.0 + Dm) / (1.0 + Dm))
        self.c0 = (1.0 + Dm) / (2.0 + Dm)
        self._solve()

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
        W = Vp + V / r[:, None]                      # om = v' + v/r  (row)
        return V, Vp, P, Pp, T, W

    def _solve(self):
        kap, ls1, ls2, n = self.kap, self.ls1, self.ls2, self.n
        V1, Vp1, P1, Pp1, T1, W1 = [x[0] for x in self.rows(1.0)]
        Vk, Vpk, Pk, Ppk, Tk, Wk = [x[0] for x in self.rows(kap)]
        M = np.vstack([V1 - ls1 * T1,
                       Vk + ls1 * Tk,
                       P1 - n * W1 - ls2 * Pp1,
                       Pk - n * Wk + ls2 * Ppk])
        b = np.array([1.0, self.om2 * kap, self.chi, self.chi * self.om2])
        self.M, self.b = M, b
        self.cond = np.linalg.cond(M)
        self.Cs = np.linalg.solve(M, b)

    def v(self, r):    return self.rows(r)[0] @ self.Cs
    def dv(self, r):   return self.rows(r)[1] @ self.Cs
    def psi(self, r):  return self.rows(r)[2] @ self.Cs
    def dpsi(self, r): return self.rows(r)[3] @ self.Cs
    def T(self, r):    return self.rows(r)[4] @ self.Cs
    def om(self, r):   return self.rows(r)[5] @ self.Cs

    def G_r(self, r):
        r = np.atleast_1d(np.asarray(r, dtype=float))
        return r**2 * self.T(r) + self.Dm / self.lm**2 * r * self.dpsi(r)

    def G_closed(self):
        return -(2.0 + self.Dm) * self.Cs[3]

    def psi_w(self, r, Omw):
        """Wall microrotation psi_w = chi*Omega_w + n*om (at r)."""
        return self.chi * Omw + self.n * self.om(r)


def wall_condition(name, **kw):
    chi, n = WALL_CONDITIONS[name]
    return WallConditionSolution(chi=chi, n=n, **kw)


if __name__ == "__main__":
    print("kap=2, Dm=0.5, lm=2, ls2=Dm*ls1, om2=0")
    for name in ["a", "b", "c"]:
        for ls1 in [0.0, 0.1]:
            s = wall_condition(name, kap=2.0, Dm=0.5, lm=2.0, ls1=ls1)
            print(f"  condition {name:3s} ls1={ls1:4.2f}: C={s.Cs}  G={s.G_closed():.10f}  v(1)={s.v(1.0)[0]:.8f}  "
                  f"psi(1)={s.psi(1.0)[0]:.8f}  cond={s.cond:.2e}")
