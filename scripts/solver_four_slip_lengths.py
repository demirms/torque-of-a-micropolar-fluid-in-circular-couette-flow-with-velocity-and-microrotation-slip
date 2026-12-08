"""Closed-form solver with four independent slip lengths (lambda_s1,i, lambda_s1,o, lambda_s2,i, lambda_s2,o); reproduces the no-slip torque -4.0719 and is imported by the figure and table scripts.

Paper items: Eqs. (19), (21)-(24), (30), Sect. 3.1, Sect. 3.3, Table 2

Closed-form solver with separate slip lengths for the inner and the outer wall (ls1i, ls1o, ls2i, ls2o), with
lambda_s2 as an independent parameter. It is derived from solver_wall_conditions.WallConditionSolution (which is not
modified; only _solve is overridden). Wall condition (c): chi = 1, n = 0; om2 = 0. The module also contains the
closed-form limit formulas (numpy), Eqs. (22) and (24), and the sensitivities of Eq. (30).
  __main__:
    1) Difference from WallConditionSolution for equal values (G, C, v(1), psi(1)): exact equality is expected
       (same operations).
    2) No-slip limit: G(0,0,0,0) = WallConditionSolution(0,0).
    3) Limit formulas versus the solver (oo = 1e8) with separate values.
    4) Per-wall sensitivity: central difference (closed form, h = 1e-6 relative) versus T(1)^2, kap T(kap)^2,
       g psi'(1)^2, g kap psi'(kap)^2 - 7 sets.

Run: python scripts/solver_four_slip_lengths.py
"""
import numpy as np
from scipy.special import iv, kv
from solver_wall_conditions import WallConditionSolution


class FourSlipSolution(WallConditionSolution):
    """Solution with separate slip lengths; condition (c) psi_w = Omega_w, n = 0."""

    def __init__(self, kap=2.0, Dm=0.5, lm=2.0, l1i=0.0, l1o=0.0, l2i=0.0, l2o=0.0, om2=0.0):
        self.l1i, self.l1o, self.l2i, self.l2o = float(l1i), float(l1o), float(l2i), float(l2o)
        super().__init__(kap, Dm, lm, ls1=l1i, ls2=l2i, chi=1.0, n=0.0, om2=om2)

    def _solve(self):
        kap = self.kap
        V1, Vp1, P1, Pp1, T1, W1 = [x[0] for x in self.rows(1.0)]
        Vk, Vpk, Pk, Ppk, Tk, Wk = [x[0] for x in self.rows(kap)]
        M = np.vstack([V1 - self.l1i * T1,
                       Vk + self.l1o * Tk,
                       P1 - self.l2i * Pp1,
                       Pk + self.l2o * Ppk])
        b = np.array([1.0, self.om2 * kap, 1.0, self.om2])
        self.M, self.b = M, b
        self.cond = np.linalg.cond(M)
        self.Cs = np.linalg.solve(M, b)

    def sensitivities(self):
        """Sensitivities, Eq. (30): (dG/dls1i, dG/dls1o, dG/dls2i, dG/dls2o)."""
        k, g = self.kap, self.Dm / self.lm**2
        T1, Tk = self.T(1.0)[0], self.T(k)[0]
        p1, pk = self.dpsi(1.0)[0], self.dpsi(k)[0]
        return np.array([T1**2, k * Tk**2, g * p1**2, g * k * pk**2])

    def wall_dissipations(self):
        """Wall dissipations, Eq. (28): D_in = ls1i T(1)^2 + g ls2i psi'(1)^2 ; D_out = kap[ls1o T(kap)^2 + g ls2o psi'(kap)^2]."""
        k, g = self.kap, self.Dm / self.lm**2
        T1, Tk = self.T(1.0)[0], self.T(k)[0]
        p1, pk = self.dpsi(1.0)[0], self.dpsi(k)[0]
        return self.l1i * T1**2 + g * self.l2i * p1**2, k * (self.l1o * Tk**2 + g * self.l2o * pk**2)


def Lq_np(kap, Dm, lm):
    q = lm * np.sqrt((2 + Dm) / (1 + Dm)); x, y = q, q * kap
    Dl = iv(1, x) * kv(1, y) - iv(1, y) * kv(1, x)
    E = (kap * kv(1, y) - kv(1, x)) * (iv(0, x) - iv(0, y)) + (kap * iv(1, y) - iv(1, x)) * (kv(0, x) - kv(0, y))
    return -E / (q * Dl)


def G_N(kap, l1i, l1o):
    """Newtonian + separate slip: 1/|G| = (kap^2-1)/(2kap^2) + l1i + l1o/kap^3."""
    return -1.0 / ((kap**2 - 1) / (2 * kap**2) + l1i + l1o / kap**3)


def G_ii(kap, Dm, l1i, l1o):
    """ls2i, ls2o -> oo (couple-stress-free walls)."""
    return -1.0 / ((kap**2 - 1) / ((2 + Dm) * kap**2) + l1i + l1o / kap**3)


def G_i(kap, Dm, lm, l2i, l2o):
    """ls1i, ls1o -> oo (perfect velocity slip)."""
    g = Dm / lm**2
    return -g * kap / (kap * l2i + l2o + Lq_np(kap, Dm, lm))


def G1_iii(kap, Dm, lm, ai, ao, ri, ro):
    g = Dm / lm**2; Y1 = 1 / ai + g / ri; Y2 = kap**3 / ao + g * kap / ro
    return -Y1 * Y2 / (Y1 + Y2), Y1 / (Y1 + Y2)


if __name__ == "__main__":
    INF = 1e8
    print("1) Equal values: FourSlipSolution(l, l, m, m) vs WallConditionSolution(ls1=l, ls2=m, chi=1, n=0)")
    emax = 0.0
    for (kap, Dm, lm) in [(2, .5, 2), (1.25, 5, 10), (4, 2, .5)]:
        for (l, m) in [(0, 0), (0.1, 0.05), (1, 1), (10, 0.05), (1e-3, 1e2)]:
            A = WallConditionSolution(kap, Dm, lm, l, m, chi=1.0, n=0.0); B = FourSlipSolution(kap, Dm, lm, l, l, m, m)
            d = max(np.max(abs(A.Cs - B.Cs)), abs(A.G_closed() - B.G_closed()),
                    abs(A.v(1.0)[0] - B.v(1.0)[0]), abs(A.psi(1.0)[0] - B.psi(1.0)[0]))
            emax = max(emax, d)
    print(f"  45 fields (15 cases x C, G, v(1), psi(1)) : max |difference| = {emax:.1e}")
    s0 = FourSlipSolution(2, .5, 2)
    print(f"2) No slip: G(0,0,0,0) = {s0.G_closed():+.10f}  (WallConditionSolution: {WallConditionSolution(2, .5, 2, 0, 0).G_closed():+.10f})")

    print("\n3) Limit formulas vs solver (oo = 1e8), separate values")
    for (kap, Dm, lm, l1i, l1o) in [(2, .5, 2, 0.1, 0.0), (2, .5, 2, 0.0, 0.1), (2, .5, 2, 0.3, 1.2), (4, 2, .5, 0.05, 0.5), (1.25, 1, 10, 1, 0.2)]:
        f = G_ii(kap, Dm, l1i, l1o); n = FourSlipSolution(kap, Dm, lm, l1i, l1o, INF, INF).G_closed()
        print(f"  (ii) kap={kap}, Dm={Dm}, lm={lm}, ls1i={l1i}, ls1o={l1o}: formula {f:+.10f}, solver {n:+.10f}, relative {abs(f - n) / abs(f):.1e}")
    for (kap, Dm, lm, l2i, l2o) in [(2, .5, 2, 0.05, 0.0), (2, .5, 2, 0.0, 0.05), (2, .5, 2, 0.5, 2.0), (4, 2, .5, 0.01, 0.1), (1.25, 1, 10, 1, 0.3)]:
        f = G_i(kap, Dm, lm, l2i, l2o); n = FourSlipSolution(kap, Dm, lm, INF, INF, l2i, l2o).G_closed()
        print(f"  (i)  kap={kap}, Dm={Dm}, lm={lm}, ls2i={l2i}, ls2o={l2o}: formula {f:+.10f}, solver {n:+.10f}, relative {abs(f - n) / abs(f):.1e}")
    for (kap, Dm, lm, ai, ao, ri, ro) in [(2, .5, 2, 1, 2, .5, .1), (2, .5, 2, 1, .2, .05, 1), (4, 2, .5, .3, 1, 1, 3)]:
        L = 1e6
        G1, c = G1_iii(kap, Dm, lm, ai, ao, ri, ro)
        s = FourSlipSolution(kap, Dm, lm, ai * L, ao * L, ri * L, ro * L)
        print(f"  (iii) kap={kap}, Dm={Dm}, lm={lm}, (ai,ao,ri,ro)=({ai},{ao},{ri},{ro}): L*G = {L * s.G_closed():+.8f}, G1 = {G1:+.8f}, "
              f"relative {abs(L * s.G_closed() - G1) / abs(G1):.1e}; v(1.5)/1.5 = {s.v(1.5)[0] / 1.5:.8f}, c = {c:.8f}")
    print("  Newtonian limit (Dm = 1e-9, ls2 = 0.05 at both walls):")
    for (l1i, l1o) in [(0.2, 0), (0, 0.2), (0.1, 0.4)]:
        f = G_N(2.0, l1i, l1o); n = FourSlipSolution(2.0, 1e-9, 2.0, l1i, l1o, 0.05, 0.05).G_closed()
        print(f"   ls1i={l1i}, ls1o={l1o}: G_N = {f:+.10f}, solver {n:+.10f}, relative {abs(f - n) / abs(f):.1e}")

    print("\n4) Sensitivity per wall: central difference (closed form) vs formulas of Eq. (30)")
    print("   set                                   | FD (ls1i, ls1o, ls2i, ls2o)                          | max relative")
    emax = 0.0
    for (kap, Dm, lm, x) in [(2, .5, 2, [0, 0, 0, 0]), (2, .5, 2, [.1, .1, .05, .05]), (2, .5, 2, [.1, 0, .05, .05]),
                             (2, .5, 2, [0, 1, 0, .5]), (2, 5, 2, [.3, 2, 1, .01]), (1.25, 1, .5, [.3, .03, 3, .2]),
                             (4, .5, 10, [10, .1, .01, 1])]:
        x = np.array(x, float); s = FourSlipSolution(kap, Dm, lm, *x); F = s.sensitivities(); fd = np.zeros(4)
        for j in range(4):
            h = 1e-6 * max(x[j], 1e-2)
            if x[j] == 0:
                e1 = x.copy(); e1[j] = h; e2 = x.copy(); e2[j] = 2 * h
                fd[j] = (-3 * s.G_closed() + 4 * FourSlipSolution(kap, Dm, lm, *e1).G_closed() - FourSlipSolution(kap, Dm, lm, *e2).G_closed()) / (2 * h)
            else:
                e1 = x.copy(); e1[j] += h; e2 = x.copy(); e2[j] -= h
                fd[j] = (FourSlipSolution(kap, Dm, lm, *e1).G_closed() - FourSlipSolution(kap, Dm, lm, *e2).G_closed()) / (2 * h)
        rel = np.max(abs(fd - F) / abs(F)); emax = max(emax, rel)
        print(f"   kap={kap}, Dm={Dm}, lm={lm}, ls={x.tolist()} | {np.array2string(fd, precision=6)} | {rel:.1e}")
        print(f"   {'':38s}   formula: {np.array2string(F, precision=6)}")
    print(f"  largest relative difference: {emax:.1e}")
