r"""Checks the variational derivation of the slip-sensitivity identity (30): natural boundary conditions of the functional (29), Euler-Lagrange residuals, minimum = input power and envelope-theorem derivatives in 40-digit arithmetic.

Paper items: Eq. (27), Eq. (29), Eq. (30), Sect. 3.2, Sect. 3.3, Conclusion 1

Check of the derivation of the slip-sensitivity identity (30) from the minimum-dissipation (variational)
principle and the envelope theorem.
Dimensionless functional (power unit 2 pi L mu_v Omega^2 R^2), Eq. (29):
  F[v,psi] = int_1^kappa Phi(v,psi) r dr
           + (v(1)-1)^2/ls1i + kappa v(kappa)^2/ls1o
           + g (psi(1)-1)^2/ls2i + g kappa psi(kappa)^2/ls2o,
  Phi = (1+Dm/2) gdot^2 + 2 Dm (omega/2 - psi)^2 + g psi'^2,
  gdot = v' - v/r, omega = v' + v/r.
Checks:
 (a) sympy: the natural boundary conditions of F are Eq. (15); dL/dv' = 2 r T.
 (b) The Euler-Lagrange equations vanish on the closed-form solution (17) (arbitrary C), i.e. they are Eqs. (13).
 (c) On the solution F = -G (power balance, Eqs. (27)-(28)).
 (d) Envelope theorem: dF_min/dlambda = dF/dlambda|solution; its equality with -T(1)^2 etc. and the comparison
     of dG/dlambda with a central difference (Eq. (30)).
 (e) Minimality: F(solution + eps*eta) - F(solution) > 0, with a random polynomial eta that does not satisfy
     the boundary condition; the first variation is ~ 0.

Run: python scripts/check_symbolic_variational_identity.py
"""
import random
import sympy as sp
import mpmath as mp

mp.mp.dps = 40

# ---------------- (a) symbolic: natural boundary conditions ----------------
r, Dm, g = sp.symbols('r Delta_m g', positive=True)
V, Vp, P, Pp = sp.symbols('v vp psi psip')
Lag = ((1 + Dm/2)*(Vp - V/r)**2 + 2*Dm*((Vp + V/r)/2 - P)**2 + g*Pp**2)*r
T_expr = (1 + Dm)*Vp - V/r - Dm*P
chk1 = sp.simplify(sp.diff(Lag, Vp) - 2*r*T_expr)
chk2 = sp.simplify(sp.diff(Lag, Pp) - 2*g*r*Pp)
print('(a) dL/dv\' - 2 r T =', chk1, ';  dL/dpsi\' - 2 g r psi\' =', chk2)
# natural BC: r=1: -dL/dv' + d/dv(1) [(v-1)^2/l] = 0 -> -2T + 2(v-1)/l = 0 -> v = 1 + l T
l1i, l1o, l2i, l2o, kap = sp.symbols('l1i l1o l2i l2o kappa', positive=True)
v1, T1, vk, Tk, p1, pp1, pk, ppk = sp.symbols('v1 T1 vk Tk p1 pp1 pk ppk')
nbc = [sp.solve(-2*T1 + 2*(v1 - 1)/l1i, v1)[0] - (1 + l1i*T1),
       sp.solve(2*kap*Tk + 2*kap*vk/l1o, vk)[0] - (-l1o*Tk),
       sp.solve(-2*g*pp1 + 2*g*(p1 - 1)/l2i, p1)[0] - (1 + l2i*pp1),
       sp.solve(2*g*kap*ppk + 2*g*kap*pk/l2o, pk)[0] - (-l2o*ppk)]
print('(a) natural boundary conditions - Eq. (15) differences:', [sp.simplify(x) for x in nbc])
# Euler-Lagrange expressions (for the numerical check)
rr = sp.symbols('rr', positive=True)
vf, pf = sp.Function('v')(rr), sp.Function('psi')(rr)
Lf = Lag.subs({V: vf, Vp: vf.diff(rr), P: pf, Pp: pf.diff(rr), r: rr})
EL0 = sp.euler_equations(Lf, [vf, pf], rr)
d_syms = sp.symbols('v0 v1d v2d p0 p1d p2d')
_rep = {vf.diff(rr, 2): d_syms[2], pf.diff(rr, 2): d_syms[5]}
_rep1 = {vf.diff(rr): d_syms[1], pf.diff(rr): d_syms[4]}
_rep0 = {vf: d_syms[0], pf: d_syms[3]}
EL = [((e.lhs - e.rhs).subs(_rep).subs(_rep1).subs(_rep0)) for e in EL0]
EL_f = [sp.lambdify((rr, Dm, g) + d_syms, e, 'mpmath') for e in EL]


def bessel_rows(rb, q, a, c0):
    I0, I1 = mp.besseli(0, q*rb), mp.besseli(1, q*rb)
    K0, K1 = mp.besselk(0, q*rb), mp.besselk(1, q*rb)
    Vr = [c0*rb, a/q*I1, -a/q*K1, 1/rb]
    Vd = [c0, a*(I0 - I1/(q*rb)), a*(K0 + K1/(q*rb)), -1/rb**2]
    Ps = [c0, I0, K0, 0]
    Pd = [0, q*I1, -q*K1, 0]
    return Vr, Vd, Ps, Pd


class ClosedFormSolution40:
    """Closed-form solution of system (19) in 40-digit arithmetic (mpmath)."""

    def __init__(s, k, dm, lm, li, lo, mi, mo):
        s.k, s.dm, s.lm = mp.mpf(k), mp.mpf(dm), mp.mpf(lm)
        s.a = s.dm/(1 + s.dm)
        s.q = mp.sqrt(s.lm**2*(2 - s.a))
        s.c0 = s.lm**2/s.q**2
        s.g = s.dm/s.lm**2
        s.lam = [mp.mpf(li), mp.mpf(lo), mp.mpf(mi), mp.mpf(mo)]
        s.solve()

    def T_row(s, rb):
        Vr, Vd, Ps, _ = bessel_rows(rb, s.q, s.a, s.c0)
        return [(1 + s.dm)*Vd[j] - Vr[j]/rb - s.dm*Ps[j] for j in range(4)]

    def solve(s):
        li, lo, mi, mo = s.lam
        V1, _, P1, Pd1 = bessel_rows(mp.mpf(1), s.q, s.a, s.c0)
        Vk, _, Pk, Pdk = bessel_rows(s.k, s.q, s.a, s.c0)
        T1, Tk = s.T_row(mp.mpf(1)), s.T_row(s.k)
        M = mp.matrix([[V1[j] - li*T1[j] for j in range(4)],
                       [Vk[j] + lo*Tk[j] for j in range(4)],
                       [P1[j] - mi*Pd1[j] for j in range(4)],
                       [Pk[j] + mo*Pdk[j] for j in range(4)]])
        s.C = mp.lu_solve(M, mp.matrix([1, 0, 1, 0]))
        s.G = -(2 + s.dm)*s.C[3]

    def dot(s, row):
        return sum(row[j]*s.C[j] for j in range(4))

    def fields(s, rb):
        Vr, Vd, Ps, Pd = bessel_rows(rb, s.q, s.a, s.c0)
        return s.dot(Vr), s.dot(Vd), s.dot(Ps), s.dot(Pd)

    def F(s, eta=None, eps=0):
        """Functional; eta = (ev, evp, ep, epp) perturbation functions."""
        dm, g, k = s.dm, s.g, s.k
        li, lo, mi, mo = s.lam

        def fld(rb):
            v, vp, p, pp = s.fields(rb)
            if eta is not None:
                v += eps*eta[0](rb); vp += eps*eta[1](rb)
                p += eps*eta[2](rb); pp += eps*eta[3](rb)
            return v, vp, p, pp

        def phi_r(rb):
            v, vp, p, pp = fld(rb)
            return ((1 + dm/2)*(vp - v/rb)**2 + 2*dm*((vp + v/rb)/2 - p)**2
                    + g*pp**2)*rb
        bulk = mp.quad(phi_r, [1, (1 + k)/2, k])
        v1, _, p1, _ = fld(mp.mpf(1))
        vk, _, pk, _ = fld(k)
        wall = ((v1 - 1)**2/li + k*vk**2/lo + g*(p1 - 1)**2/mi + g*k*pk**2/mo)
        return bulk + wall, bulk

    def sens_identity(s):
        T1 = s.dot(s.T_row(mp.mpf(1)))
        Tk = s.dot(s.T_row(s.k))
        _, _, _, pp1 = s.fields(mp.mpf(1))
        _, _, _, ppk = s.fields(s.k)
        return [T1**2, s.k*Tk**2, s.g*pp1**2, s.g*s.k*ppk**2]


# ---------------- (b) Euler-Lagrange on the closed-form solution ----------------
random.seed(8)
print('\n(b) Euler-Lagrange residuals on solution (17), arbitrary C:')
mx_el = 0
for it in range(6):
    dm = random.uniform(0.05, 5); lm = random.uniform(0.5, 10)
    a = dm/(1 + dm); q = mp.sqrt(lm**2*(2 - a)); c0 = lm**2/q**2
    C = [mp.mpf(random.uniform(-1, 1)) for _ in range(4)]
    vfun = lambda x: c0*C[0]*x + a/q*(C[1]*mp.besseli(1, q*x) - C[2]*mp.besselk(1, q*x)) + C[3]/x
    pfun = lambda x: c0*C[0] + C[1]*mp.besseli(0, q*x) + C[2]*mp.besselk(0, q*x)
    gg = dm/lm**2
    for x in [mp.mpf('1.3'), mp.mpf('1.77')]:
        vals = [mp.diff(vfun, x, n) for n in range(3)] + [mp.diff(pfun, x, n) for n in range(3)]
        scale = max(abs(z) for z in vals)
        for ef in EL_f:
            mx_el = max(mx_el, abs(ef(x, mp.mpf(dm), mp.mpf(gg), *vals))/scale)
print('    max |EL| / max|v, v\', v\'\', psi, psi\', psi\'\'| =', mp.nstr(mx_el, 3))

# ---------------- (c)-(e) numerical ----------------
print('\n(c)-(e) random parameter sets (four different slip lengths):')
mx_c = mx_d = mx_fd = mx_first = 0
min_second = mp.inf
for it in range(8):
    k = random.uniform(1.25, 4); dm = random.uniform(0.05, 5); lm = random.uniform(0.5, 10)
    lam = [10**random.uniform(-2, 1) for _ in range(4)]
    s = ClosedFormSolution40(k, dm, lm, *lam)
    Fv, bulk = s.F()
    mx_c = max(mx_c, abs(Fv + s.G)/abs(s.G))
    # (d) envelope: dF/dlambda|solution (explicit dependence only) = -(slip^2)/lambda^2
    v1, _, p1, pp1 = s.fields(mp.mpf(1)); vk, _, pk, ppk = s.fields(s.k)
    partial = [-(v1 - 1)**2/s.lam[0]**2, -s.k*vk**2/s.lam[1]**2,
               -s.g*(p1 - 1)**2/s.lam[2]**2, -s.g*s.k*pk**2/s.lam[3]**2]
    ident = s.sens_identity()
    for j in range(4):
        mx_d = max(mx_d, abs(-partial[j] - ident[j])/abs(ident[j]))
        h = s.lam[j]*mp.mpf('1e-12')
        lp = list(s.lam); lp[j] += h
        lmn = list(s.lam); lmn[j] -= h
        dG = (ClosedFormSolution40(k, dm, lm, *lp).G - ClosedFormSolution40(k, dm, lm, *lmn).G)/(2*h)
        mx_fd = max(mx_fd, abs(dG - ident[j])/abs(ident[j]))
    # (e) minimality: polynomial perturbation without imposed BC
    cf = [mp.mpf(random.uniform(-1, 1)) for _ in range(6)]
    ev = lambda x: cf[0] + cf[1]*x + cf[2]*x**2
    evp = lambda x: cf[1] + 2*cf[2]*x
    ep = lambda x: cf[3] + cf[4]*x + cf[5]*x**2
    epp = lambda x: cf[4] + 2*cf[5]*x
    eta = (ev, evp, ep, epp)
    e = mp.mpf('1e-6')
    Fp, _ = s.F(eta, e); Fm, _ = s.F(eta, -e)
    first = (Fp - Fm)/(2*e)
    second = (Fp + Fm - 2*Fv)/e**2
    mx_first = max(mx_first, abs(first))
    min_second = min(min_second, second)
    print('  set %d: k=%.3f Dm=%.3f lm=%.3f lam=(%s)  G=%s  F-(-G)=%.2e  2nd var=%s'
          % (it, k, dm, lm, ', '.join('%.3g' % x for x in lam), mp.nstr(s.G, 12),
             float(Fv + s.G), mp.nstr(second, 6)))
print('(c) max |F_min + G|/|G|                      =', mp.nstr(mx_c, 3))
print('(d) max |dF/dlam|_solution + identity (30)| relative =', mp.nstr(mx_d, 3))
print('(d) max |dG/dlam (central difference) - (30)| relative =', mp.nstr(mx_fd, 3))
print('(e) max |first variation|                    =', mp.nstr(mx_first, 3))
print('(e) min second variation (must be > 0)       =', mp.nstr(min_second, 6))
ok = (chk1 == 0 and chk2 == 0 and all(sp.simplify(x) == 0 for x in nbc)
      and mx_el < 1e-15 and mx_c < 1e-25 and mx_d < 1e-25 and mx_fd < 1e-8
      and mx_first < 1e-8 and min_second > 0)
print('\nRESULT:', 'PASSED' if ok else 'FAILED')
