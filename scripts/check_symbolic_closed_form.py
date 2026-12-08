"""SymPy substitution checks of the dimensionless problem, the closed-form solution, the torque -(2+Delta_m) C4 and the Newtonian slip limit (-8/3 for kappa=2).

Paper items: Eqs. (11)-(15), Eq. (16), Eqs. (17)-(18), Eq. (20), Eq. (21), Eq. (24), Eq. (27), Sect. 3.1, Sect. 3.3

SymPy substitution check of Sects. 2 and 3.1 of the paper (nondimensionalisation, analytical solution,
torque, pressure, limiting cases).
    1) The dimensional equations (angular momentum balance and the boundary conditions) are
       nondimensionalised with the scales and parameters of Eqs. (11)-(12) and compared with the dimensionless
       field equations (13), the shear stress (14) and the slip conditions of Eq. (15).
    2) The general solution (17) and its derivatives are substituted into the ODEs and the residuals are tested
       for 0 (Bessel derivatives via SymPy; I2, K2 are reduced with the recurrence relation).
    3) The solution is substituted into the torque invariant of Eq. (20): G + (2+Dm) C4 == 0? (Eq. (21))
    4) The Newtonian limit (Eq. (24) with Delta_m = 0) and the classical Couette profile; the first-order form
       of Eq. (13).
    5) The pressure equation: differentiation returns the radial momentum equation.
    6) Dimensionless power balance, Eq. (27): d/dr[r(T v + (Dm/lm^2) psi psi')] = r Phibar.

Run: python scripts/check_symbolic_closed_form.py
"""
import sympy as sp

r, q, lm, Dm, ls1, ls2, kap = sp.symbols('rbar q lambda_m Delta_m lambda_s1 lambda_s2 kappa', positive=True)
C1, C2, C3, C4 = sp.symbols('C1:5')
I0, I1, K0, K1, I2, K2 = (lambda s: sp.besseli(0, s), lambda s: sp.besseli(1, s), lambda s: sp.besselk(0, s),
                          lambda s: sp.besselk(1, s), lambda s: sp.besseli(2, s), lambda s: sp.besselk(2, s))
results = []


def red(e):
    """Write I2, K2 in terms of I0, I1, K0, K1; simplify."""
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
    print(f'{name:62s} {status}')


# ---------------- 1) Nondimensionalisation ----------------
print('--- 1) Nondimensionalisation ---')
rd, R, Om, mu, kv, ga, b1, b2 = sp.symbols('r R Omega mu_v kappa_v gamma_v beta_1 beta_2', positive=True)
vb, pb = sp.Function('vb'), sp.Function('pb')
# dimensional fields, rbar = r/R
v = Om * R * vb(rd / R); ps = Om * pb(rd / R)
mom = (mu + kv) * sp.diff(sp.diff(rd * v, rd) / rd, rd) - kv * sp.diff(ps, rd)
angz = ga * sp.diff(rd * sp.diff(ps, rd), rd) / rd + kv * sp.diff(rd * v, rd) / rd - 2 * kv * ps
s = sp.Symbol('s', positive=True)
N1 = lambda f, g: sp.diff(sp.diff(s * f(s), s) / s, s) - Dm / (1 + Dm) * sp.diff(g(s), s)
N2 = lambda f, g: sp.diff(g(s), s, 2) + sp.diff(g(s), s) / s + lm**2 * sp.diff(s * f(s), s) / s - 2 * lm**2 * g(s)
e1 = (mom.subs(ga, kv * R**2 / lm**2).subs(kv, Dm * mu)).subs(rd, s * R).doit()
check('theta-momentum / (mu(1+Dm) Om / R) = Eq. (13a)', sp.simplify(e1 / (mu * (1 + Dm) * Om / R)) - N1(vb, pb))
e2 = (angz.subs(ga, kv * R**2 / lm**2)).subs(rd, s * R).doit()
check('z angular momentum / (kv Om / lm^2) = Eq. (13b)', sp.simplify(e2 / (kv * Om / lm**2)) - N2(vb, pb))
# shear stress and boundary conditions
trt = (mu + kv) * sp.diff(v, rd) - mu * v / rd - kv * ps
Tbar = lambda f, g: (1 + Dm) * sp.diff(f(s), s) - f(s) / s - Dm * g(s)
et = (trt.subs(kv, Dm * mu)).subs(rd, s * R).doit()
check('t_rtheta/(mu Om) = Eq. (14)', sp.simplify(et / (mu * Om)) - Tbar(vb, pb))
bc1 = (b1 * (v - Om * R) - trt).subs(kv, Dm * mu).subs(rd, R).doit()
bc1n = (vb(s) - 1 - ls1 * Tbar(vb, pb)).subs(s, 1).doit()
check('bc1 / (b1 Om R) = Eq. (15), inner velocity  [ls1=mu/(b1 R)]', sp.simplify(bc1 / (b1 * Om * R)).subs(b1, mu / (ls1 * R)) - bc1n)
bc2 = (b1 * v + trt).subs(kv, Dm * mu).subs(rd, kap * R).doit()
bc2n = (vb(s) + ls1 * Tbar(vb, pb)).subs(s, kap).doit()
check('bc2 / (b1 Om R) = Eq. (15), outer velocity', sp.simplify(bc2 / (b1 * Om * R)).subs(b1, mu / (ls1 * R)) - bc2n)
mrz = ga * sp.diff(ps, rd)
bc3 = (b2 * (ps - Om) - mrz).subs(rd, R).doit()
bc3n = (pb(s) - 1 - ls2 * sp.diff(pb(s), s)).subs(s, 1).doit()
check('bc3 / (b2 Om) = Eq. (15), inner microrotation  [ls2=ga/(b2 R)]', sp.simplify(bc3 / (b2 * Om)).subs(b2, ga / (ls2 * R)) - bc3n)
bc4 = (b2 * ps + mrz).subs(rd, kap * R).doit()
bc4n = (pb(s) + ls2 * sp.diff(pb(s), s)).subs(s, kap).doit()
check('bc4 / (b2 Om) = Eq. (15), outer microrotation', sp.simplify(bc4 / (b2 * Om)).subs(b2, ga / (ls2 * R)) - bc4n)
# torque nondim
Gd = (rd**2 * trt + rd * mrz).subs(ga, kv * R**2 / lm**2).subs(kv, Dm * mu).subs(rd, s * R).doit()
Gn = s**2 * Tbar(vb, pb) + Dm / lm**2 * s * sp.diff(pb(s), s)
check('(r^2 t + r m)/(mu Om R^2) = Eq. (20)', sp.simplify(Gd / (mu * Om * R**2)) - Gn)

# ---------------- 2) General solution ----------------
print('--- 2) General solution (Eqs. (16)-(18)) ---')
a = Dm / (1 + Dm)
qv = lm * sp.sqrt((2 + Dm) / (1 + Dm))
c0 = (1 + Dm) / (2 + Dm)
lmq = q * sp.sqrt((1 + Dm) / (2 + Dm))   # write lm in terms of q (avoids the root-simplification problem)
check('q^2 = lm^2 (2-a) = lm^2 (2+Dm)/(1+Dm)', lm**2 * (2 - a) - qv**2)
check('c0 = lm^2/q^2', lm**2 / qv**2 - c0)
check('(1+a c0)/2 = (1+Dm)/(2+Dm)', (1 + a * c0) / 2 - (1 + Dm) / (2 + Dm))
x = q * r
psi = c0 * C1 + C2 * I0(x) + C3 * K0(x)
vv = (1 + Dm) / (2 + Dm) * C1 * r + a / q * (C2 * I1(x) - C3 * K1(x)) + C4 / r
dv_t = (1 + Dm) / (2 + Dm) * C1 + a * (C2 * (I0(x) - I1(x) / x) + C3 * (K0(x) + K1(x) / x)) - C4 / r**2
dpsi_t = q * (C2 * I1(x) - C3 * K1(x))
check("dv/dr = V'.C (Eq. (18))", sp.diff(vv, r) - dv_t)
check("dpsi/dr = Psi'.C (Eq. (18))", sp.diff(psi, r) - dpsi_t)
om = sp.diff(r * vv, r) / r
check('first integral, Eq. (16): om - C1 - a psi (q=q(lm,Dm))', (om - C1 - a * psi).subs(lm, lmq))
res1 = sp.diff(om, r) - a * sp.diff(psi, r)
check('Eq. (13a) residual', res1)
res2 = sp.diff(psi, r, 2) + sp.diff(psi, r) / r + lm**2 * om - 2 * lm**2 * psi
check('Eq. (13b) residual (q = q(lm,Dm))', res2.subs(lm, lmq))
check('modified Bessel equation residual', (sp.diff(psi, r, 2) + sp.diff(psi, r) / r - qv**2 * psi + lm**2 * C1).subs(lm, lmq))
# first-order form of Eq. (13)
vf, pf = sp.Function('v')(r), sp.Function('p')(r)
fo1 = (-sp.diff(vf, r) / r + vf / r**2 + a * sp.diff(pf, r))
fo2 = (-sp.diff(pf, r) / r - lm**2 * (sp.diff(vf, r) + vf / r) + 2 * lm**2 * pf)
check("first-order form v'' <-> Eq. (13a)", (sp.diff(vf, r, 2) - fo1) - (sp.diff(sp.diff(r * vf, r) / r, r) - a * sp.diff(pf, r)))
check("first-order form psi'' <-> Eq. (13b)",
      (sp.diff(pf, r, 2) - fo2) - (sp.diff(pf, r, 2) + sp.diff(pf, r) / r + lm**2 * sp.diff(r * vf, r) / r - 2 * lm**2 * pf))

# ---------------- 3) Torque ----------------
print('--- 3) Torque (Eq. (20) -> Eq. (21)) ---')
T = (1 + Dm) * sp.diff(vv, r) - vv / r - Dm * psi
G = r**2 * T + Dm / lm**2 * r * sp.diff(psi, r)
check('G + (2+Dm) C4 == 0  (q = q(lm,Dm))', (G + (2 + Dm) * C4).subs(lm, lmq))
check('dG/dr == 0', sp.diff(G, r).subs(lm, lmq))

# ---------------- 4) Newtonian limit ----------------
print('--- 4) Newtonian limit (Eq. (24) with Dm = 0) ---')
An, Bn = sp.symbols('A B')
vn = An * r + Bn / r
Tn = sp.diff(vn, r) - vn / r
e_bc1 = sp.expand((vn - 1 - ls1 * Tn).subs(r, 1))
e_bc2 = sp.expand((vn + ls1 * Tn).subs(r, kap))
check('BC1 <=> A + (1+2ls1)B = 1', e_bc1 - (An + (1 + 2 * ls1) * Bn - 1))
check('BC2 <=> kap A + (1/kap - 2 ls1/kap^2) B = 0', e_bc2 - (kap * An + (1 / kap - 2 * ls1 / kap**2) * Bn))
solN = sp.solve([e_bc1, e_bc2], [An, Bn], dict=True)[0]
print('   Newton + slip closed form: A =', sp.factor(solN[An]), ',  B =', sp.factor(solN[Bn]))
check('ls1=0: A = -1/(kap^2-1)', solN[An].subs(ls1, 0) + 1 / (kap**2 - 1))
check('ls1=0: B = kap^2/(kap^2-1)', solN[Bn].subs(ls1, 0) - kap**2 / (kap**2 - 1))
Gn0 = sp.simplify(-2 * solN[Bn])
print('   Newton + slip torque G = -2B =', sp.factor(Gn0), ';  kap=2, ls1=0:', Gn0.subs({ls1: 0, kap: 2}))
check('Dm->0: -(2+Dm)C4 -> -2C4', (-(2 + Dm) * C4).subs(Dm, 0) + 2 * C4)

# ---------------- 5) Pressure ----------------
print('--- 5) Pressure (radial momentum balance) ---')
rho = sp.Symbol('rho', positive=True)
vbf = sp.Function('vbar')
p1 = sp.Symbol('p_R')
pr = p1 + rho * Om**2 * R**2 * sp.Integral(vbf(s)**2 / s, (s, 1, rd / R))
lhs = sp.diff(pr, rd)
rhs = rho * (Om * R * vbf(rd / R))**2 / rd
check('d(pressure)/dr = radial momentum equation', sp.simplify(lhs - rhs))

# ---------------- 6) Power balance ----------------
print('--- 6) Dimensionless power balance (Eq. (27)) ---')
gd = r * sp.diff(vv / r, r)
Phib = (1 + Dm / 2) * gd**2 + 2 * Dm * (om / 2 - psi)**2 + Dm / lm**2 * sp.diff(psi, r)**2
flux = r * (T * vv + Dm / lm**2 * psi * sp.diff(psi, r))
check('d(flux)/dr - r Phibar == 0 (on the solution)', (sp.diff(flux, r) - r * Phib).subs(lm, lmq))

n_diff = sum(1 for s_ in results if not s_[1].startswith('identical'))
print(f'\nTotal checks: {len(results)}, differences found: {n_diff}')
