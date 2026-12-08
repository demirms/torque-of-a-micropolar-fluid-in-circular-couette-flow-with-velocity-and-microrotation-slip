"""SymPy check of the generalised microrotation wall condition (wall rotation, zero, spin): dimensionless rows of the boundary conditions, limits, objectivity and the wall dissipation.

Paper items: Eq. (10), Eq. (13), Eq. (15), Eqs. (16)-(19), Eq. (24), Eqs. (27)-(28), Sect. 2 (wall conditions psi_w = chi Omega_w + n omega), Sect. 4 (other wall conditions)

Each check is 'identical (0)' if sympy simplify(difference) == 0. The microrotation wall condition is
psi_w = chi*Omega_w + n*omega: the wall-rotation condition of the paper is chi = 1, n = 0, zero wall
microrotation is chi = n = 0 and the spin conditions are chi = 0, 0 < n <= 1/2.
  1) Dimensional condition  beta2[psi - chi*Omega_w - n*(1/r) d(r v)/dr] = +/- gamma psi'
     -> dimensionless rows.
  2) Row identity  W = V' + V/r = e1 + a*Psi  (first integral, first-order form of Eq. (13), Eq. (16)).
  3) With the general solution substituted, the condition expression = (row . C - right-hand side).
  4) Limits: ls2 -> 0 (Dirichlet forms); Dm -> 0: velocity rows independent of Psi',
     Newton + slip solution (om2 included) the same for all three conditions (Eq. (24) with Dm = 0).
  5) Condition n = 1/2, chi = 0: psi = om/2 = constant, v = A r + B/r is the exact solution (every lm, ls2);
     effective viscosity mu+kappa/2, effective slip length ls1(1+Dm/2).
  6) Objectivity: rigid rotation (om2 = 1, v = r, psi = 1) is a solution only when chi = 1 - 2n.
  7) Interface (wall) dissipation: power balance  P_motor - int Phi r dr = D_in + D_out (Eqs. (27)-(28)) and the
     expressions for D_in, D_out after substitution of the boundary condition.

Run: python scripts/check_symbolic_wall_condition.py
"""
import sympy as sp

results = []


def red(e):
    e = sp.expand(sp.sympify(e).doit())
    e = e.replace(lambda u: isinstance(u, sp.besseli) and u.args[0] == 2,
                  lambda u: sp.besseli(0, u.args[1]) - 2 * sp.besseli(1, u.args[1]) / u.args[1])
    e = e.replace(lambda u: isinstance(u, sp.besselk) and u.args[0] == 2,
                  lambda u: sp.besselk(0, u.args[1]) + 2 * sp.besselk(1, u.args[1]) / u.args[1])
    return sp.simplify(sp.expand(e))


def check(name, difference):
    f = red(difference)
    status = 'identical (0)' if f == 0 else f'DIFFERENCE: {f}'
    results.append((name, status))
    print(f'{name:70s} {status}')


r, q, lm, Dm, ls1, ls2, kap, chi, n, om2 = sp.symbols('rbar q lambda_m Delta_m lambda_s1 lambda_s2 kappa chi n omega2', positive=True)
C1, C2, C3, C4 = sp.symbols('C1:5')
I0, I1, K0, K1 = (lambda s: sp.besseli(0, s), lambda s: sp.besseli(1, s), lambda s: sp.besselk(0, s), lambda s: sp.besselk(1, s))

# ---------------- 1) dimensional -> dimensionless ----------------
print('--- 1) Dimensional condition -> dimensionless rows ---')
rd, R, Om, mu, kv, ga, b2 = sp.symbols('r R Omega mu_v kappa_v gamma_v beta_2', positive=True)
vb, pb = sp.Function('vb'), sp.Function('pb')
s = sp.Symbol('s', positive=True)
v = Om * R * vb(rd / R); ps = Om * pb(rd / R)
omd = sp.diff(rd * v, rd) / rd                      # (curl v)_z
mrz = ga * sp.diff(ps, rd)
# inner wall: Omega_w = Omega, normal +e_r ; outer wall: Omega_w = om2*Omega, normal -e_r
bc_in = (b2 * (ps - chi * Om - n * omd) - mrz).subs(rd, R).doit()
bc_out = (b2 * (ps - chi * om2 * Om - n * omd) + mrz).subs(rd, kap * R).doit()
omb = lambda f: sp.diff(s * f(s), s) / s
nd_in = (pb(s) - n * omb(vb) - ls2 * sp.diff(pb(s), s) - chi).subs(s, 1).doit()
nd_out = (pb(s) - n * omb(vb) + ls2 * sp.diff(pb(s), s) - chi * om2).subs(s, kap).doit()
check('inner wall: bc/(beta2 Omega) = Eq. (15), psi row  [ls2 = gamma/(beta2 R)]',
        sp.simplify(bc_in / (b2 * Om)).subs(b2, ga / (ls2 * R)) - nd_in)
check('outer wall: bc/(beta2 Omega) = Eq. (15), psi row',
        sp.simplify(bc_out / (b2 * Om)).subs(b2, ga / (ls2 * R)) - nd_out)

# ---------------- 2) row identity ----------------
print('--- 2) W = V\' + V/r = e1 + a Psi ---')
a = Dm / (1 + Dm); c0 = (1 + Dm) / (2 + Dm)
x = q * r
psi = c0 * C1 + C2 * I0(x) + C3 * K0(x)
vv = c0 * C1 * r + a / q * (C2 * I1(x) - C3 * K1(x)) + C4 / r
om = sp.diff(r * vv, r) / r
check('om - (C1 + a psi)', om - (C1 + a * psi))
Vrow = [c0 * r, a / q * I1(x), -a / q * K1(x), 1 / r]
Prow = [c0, I0(x), K0(x), 0]
Pprow = [0, q * I1(x), -q * K1(x), 0]
Wrow = [sp.diff(Vrow[i], r) + Vrow[i] / r for i in range(4)]
for i, e in enumerate([1, 0, 0, 0]):
    check(f'W[{i + 1}] - (e1 + a Psi)[{i + 1}]', Wrow[i] - (e + a * Prow[i]))

# ---------------- 3) general solution -> row . C ----------------
print('--- 3) Condition expression = row . C - right-hand side ---')
C = [C1, C2, C3, C4]
row_in = [(Prow[i] - n * Wrow[i] - ls2 * Pprow[i]) for i in range(4)]
row_out = [(Prow[i] - n * Wrow[i] + ls2 * Pprow[i]) for i in range(4)]
e_in = (psi - n * om - ls2 * sp.diff(psi, r) - chi).subs(r, 1)
e_out = (psi - n * om + ls2 * sp.diff(psi, r) - chi * om2).subs(r, kap)
check("inner: psi - n om - ls2 psi' - chi = row_in(1).C - chi",
        e_in - (sum(row_in[i].subs(r, 1) * C[i] for i in range(4)) - chi))
check('outer: ... = row_out(kap).C - chi om2',
        e_out - (sum(row_out[i].subs(r, kap) * C[i] for i in range(4)) - chi * om2))
check("short form: row_in = (1 - n a) Psi - n e1 - ls2 Psi'",
        sum((row_in[i] - ((1 - n * a) * Prow[i] - n * [1, 0, 0, 0][i] - ls2 * Pprow[i]))**2 for i in range(4)))

# ---------------- 4) limits ----------------
print('--- 4) Limits ---')
check('ls2 = 0: inner row -> psi(1) - n om(1) = chi (Dirichlet)',
        e_in.subs(ls2, 0) - (psi - n * om - chi).subs(r, 1))
# Dm = 0: the Psi coefficient in the T row and the C2, C3 coefficients in V' vanish
T = (1 + Dm) * sp.diff(vv, r) - vv / r - Dm * psi
Trow = [sp.diff(Vrow[i], r) * (1 + Dm) - Vrow[i] / r - Dm * Prow[i] for i in range(4)]
for i in (1, 2):
    check(f'Dm=0: velocity row, column {i + 1} (V - ls1 T) = 0', (Vrow[i] - ls1 * Trow[i]).subs(Dm, 0))
An, Bn = sp.symbols('A B')
vn = An * r + Bn / r; Tn = sp.diff(vn, r) - vn / r
e1 = sp.expand((vn - 1 - ls1 * Tn).subs(r, 1)); e2 = sp.expand((vn + ls1 * Tn - om2 * kap).subs(r, kap))
sol = sp.solve([e1, e2], [An, Bn], dict=True)[0]
check('Dm=0, om2=0: A (Newton + slip) = A', (sol[An].subs(om2, 0)) -
        sp.solve([An + (1 + 2 * ls1) * Bn - 1, kap * An + (1 / kap - 2 * ls1 / kap**2) * Bn], [An, Bn])[An])
print('   Newton + slip + outer rotation: A =', sp.factor(sol[An]), ';  B =', sp.factor(sol[Bn]))
check('Dm=0, ls1=0: classical Couette B = kap^2(1-om2)/(kap^2-1)', sol[Bn].subs(ls1, 0) - kap**2 * (1 - om2) / (kap**2 - 1))

# ---------------- 5) n = 1/2, chi = 0 ----------------
print('--- 5) n = 1/2, chi = 0: Newtonian-type exact solution ---')
Ah, Bh = sp.symbols('A_h B_h')
vh = Ah * r + Bh / r
omh = sp.diff(r * vh, r) / r
psih = omh / 2                                        # = A_h (constant)
N1 = sp.diff(sp.diff(r * vh, r) / r, r) - a * sp.diff(psih, r)
N2 = sp.diff(psih, r, 2) + sp.diff(psih, r) / r + lm**2 * omh - 2 * lm**2 * psih
check('Eq. (13a) residual (psi = om/2, v = A r + B/r)', N1)
check('Eq. (13b) residual', N2)
check("microrotation condition (both walls, every ls2): psi - om/2 -/+ ls2 psi' = 0",
        (psih - omh / 2 - ls2 * sp.diff(psih, r)).subs(r, 1)**2 + (psih - omh / 2 + ls2 * sp.diff(psih, r)).subs(r, kap)**2)
Th = (1 + Dm) * sp.diff(vh, r) - vh / r - Dm * psih
check('T = (1 + Dm/2)(v\' - v/r)  (effective viscosity mu + kappa/2)', Th - (1 + Dm / 2) * (sp.diff(vh, r) - vh / r))
Gh = r**2 * Th + Dm / lm**2 * r * sp.diff(psih, r)
check('G = -(2+Dm) B_h', Gh + (2 + Dm) * Bh)
check('inner velocity condition = Newton condition, ls1 -> ls1(1+Dm/2)',
        (vh - 1 - ls1 * Th).subs(r, 1) - (vn - 1 - ls1 * (1 + Dm / 2) * Tn).subs({An: Ah, Bn: Bh}).subs(r, 1))

# ---------------- 6) objectivity ----------------
print('--- 6) Rigid rotation (om2 = 1): v = r, psi = 1 ---')
vr, pr = r, sp.Integer(1)
omr = sp.diff(r * vr, r) / r
check('Eq. (13) residuals (rigid rotation)',
        (sp.diff(omr, r) - a * sp.diff(pr, r))**2 + (lm**2 * omr - 2 * lm**2 * pr)**2)
Tr = (1 + Dm) * sp.diff(vr, r) - vr / r - Dm * pr
check('T = 0 (no stress in rigid rotation), velocity conditions satisfied', Tr**2 + (vr - 1 - ls1 * Tr).subs(r, 1)**2 + (vr + ls1 * Tr - kap).subs(r, kap)**2)
res = (pr - n * omr - ls2 * 0 - chi).subs(r, 1)
check('microrotation residual = 1 - chi - 2n  (zero <=> chi = 1 - 2n)', res - (1 - chi - 2 * n))

# ---------------- 7) interface dissipation ----------------
print('--- 7) Power balance and wall dissipation ---')
g = Dm / lm**2
T1, v1, p1, dp1, Tk, vk, pk, dpk, w1, wk = sp.symbols('T1 v1 psi1 dpsi1 Tk vk psik dpsik om1 omk')
G1 = T1 + g * dp1                                   # G at r = 1
Gk = kap**2 * Tk + g * kap * dpk                     # G at r = kap (= G1, invariant)
vol = kap * (Tk * vk + g * pk * dpk) - (T1 * v1 + g * p1 * dp1)   # int Phi r dr (d(flux)/dr = r Phi)
P_motor = -G1 * 1 + Gk * om2                        # inner cylinder: -G*Omega ; outer cylinder: +G*om2*Omega
D_in = T1 * (v1 - 1) + g * dp1 * (p1 - 1)
D_out = kap * (-Tk * (vk - om2 * kap) - g * dpk * (pk - om2))
check('P_motor - int(Phi r) = D_in + D_out (identity, Eq. (27))', P_motor - vol - (D_in + D_out))
# substitute the boundary conditions: v1 = 1 + ls1 T1, vk = om2 kap - ls1 Tk, psi1 = chi + n om1 + ls2 dpsi1, psik = chi om2 + n omk - ls2 dpsik
sub = {v1: 1 + ls1 * T1, vk: om2 * kap - ls1 * Tk, p1: chi + n * w1 + ls2 * dp1, pk: chi * om2 + n * wk - ls2 * dpk}
check('D_in = ls1 T1^2 + g[ls2 dpsi1^2 + dpsi1 (chi + n om1 - 1)]  (Sect. 2, Eq. (28))',
        D_in.subs(sub) - (ls1 * T1**2 + g * (ls2 * dp1**2 + dp1 * (chi + n * w1 - 1))))
check('D_out = kap{ls1 Tk^2 + g[ls2 dpsik^2 - dpsik (chi om2 + n omk - om2)]}  (Sect. 2, Eq. (28))',
        D_out.subs(sub) - kap * (ls1 * Tk**2 + g * (ls2 * dpk**2 - dpk * (chi * om2 + n * wk - om2))))
check('wall-rotation condition (chi = 1, n = 0): D_in = ls1 T1^2 + g ls2 dpsi1^2 (sum of squares)',
        D_in.subs(sub).subs({chi: 1, n: 0}) - (ls1 * T1**2 + g * ls2 * dp1**2))

n_diff = sum(1 for s_ in results if not s_[1].startswith('identical'))
print('')
print(f'Total checks: {len(results)}, differences found: {n_diff}')
