"""Wall-condition thermodynamics: wall dissipation as a sum of squares for the wall-rotation reference, rigid co-rotation torque (+0.474 for zero wall microrotation) and uniqueness of the solution (null space = rigid rotation).

Paper items: Sect. 2 (Eq. (10) and the wall conditions psi_w = chi Omega_w + n omega; dissipation function, non-negativity conditions; wall dissipation as a sum of squares), Eqs. (19)-(21), Eqs. (27)-(28), Sect. 3.1 (uniqueness), Sect. 3.2, Sect. 4 (other wall conditions, +0.474)

Thermodynamics of the wall condition, admissibility (full 3D dissipation form) and uniqueness - symbolic (sympy)
plus small numerical confirmations (numpy). Every symbolic check is: sympy simplify(difference) == 0
-> 'identical (0)'.

Parts:
  (a) Decomposition of the wall dissipation, Eq. (28), for the general wall condition psi_w = chi Omega_w + n omega;
      the family chi = 1-2n. Wall rotation (chi=1, n=0): sum of squares. For 0 < n < 1/2 the couple term can be
      negative (numerical search over a grid of parameters).
  (b) n = 1/2, chi = 0: psi = om/2 = constant, v = a1 r + a2/r is an exact solution (four separate slip
      lengths, rotation ratio mu of the outer cylinder); m_rz = 0; torque formula, Eq. (24); uniqueness (energy,
      variable phi). Numerical: 20 random sets, |psi'| <= 1e-12.
  (c) Rigid co-rotation and torque: zero stress for chi = 1-2n; torque of co-rotating cylinders for the other
      conditions (+0.474 for zero wall microrotation, reference case).
  (d) Admissibility: quadratic form of the full 3D dissipation (18 variables), blocks in an orthonormal
      tensor basis, eigenvalues, leading minors; dissipation function of the Couette flow (Sect. 2); units.
  (e) Uniqueness: homogeneous problem for the wall-rotation condition; null space when all slip lengths
      are infinite.

Inputs: Eqs. (1)-(28); solver_wall_conditions.WallConditionSolution (imported, not modified).

Run: python scripts/check_symbolic_wall_thermodynamics.py
"""
import time
import numpy as np
import sympy as sp

from solver_wall_conditions import WallConditionSolution

T0 = time.time()

results = []


def red(e):
    e = sp.expand(sp.sympify(e).doit())
    e = e.replace(lambda u: isinstance(u, sp.besseli) and u.args[0] == 2,
                  lambda u: sp.besseli(0, u.args[1]) - 2 * sp.besseli(1, u.args[1]) / u.args[1])
    e = e.replace(lambda u: isinstance(u, sp.besselk) and u.args[0] == 2,
                  lambda u: sp.besselk(0, u.args[1]) + 2 * sp.besselk(1, u.args[1]) / u.args[1])
    return sp.simplify(sp.expand(e))


def check(name, difference, part):
    f = red(difference)
    status = 'identical (0)' if f == 0 else f'DIFFERENCE: {f}'
    results.append((part, name, status))
    print(f'  [{part}] {name:78s} {status}')
    return f == 0


numerical = []


def num_check(name, value, threshold, part):
    ok = bool(value <= threshold)
    numerical.append((part, name, value, threshold, ok))
    print(f'  [{part}] {name:78s} {value:.3e} (threshold {threshold:.0e}) {"PASSED" if ok else "FAILED"}')
    return ok


# ======================================================================================
print('=' * 100)
print('(a) Wall dissipation, Eq. (28), and the general wall condition psi_w = chi Omega_w + n omega')
print('=' * 100)
b1, b2 = sp.symbols('beta_1 beta_2', positive=True)
dv, mn, Omw, om, n, chi = sp.symbols('Delta_v m_n Omega_w omega n chi', real=True)
# BC (dimensional, normal pointing into the fluid):  t_(n)theta = beta1 (v - V_w),  m_(n)z = beta2 (psi - psi_w)
tn = b1 * dv
psiw = chi * Omw + n * om
psi_ = psiw + mn / b2                       # psi from the microrotation condition
Dw = tn * dv + mn * (psi_ - Omw)            # wall dissipation per unit area, t (v-V_w) + m (psi-Omega_w)
check('D_w = b1 dv^2 + b2 (psi-psi_w)^2 + m (psi_w - Omega_w)',
      Dw - (b1 * dv**2 + b2 * (psi_ - psiw)**2 + mn * (psiw - Omw)), 'a')
check('chi = 1-2n:  m (psi_w - Omega_w) = n m (omega - 2 Omega_w)',
      (mn * (psiw - Omw)).subs(chi, 1 - 2 * n) - n * mn * (om - 2 * Omw), 'a')
check('general (chi,n): m (psi_w - Omega_w) = m[(chi-1) Omega_w + n omega]',
      mn * (psiw - Omw) - mn * ((chi - 1) * Omw + n * om), 'a')
check('n = 0, chi = 1 (wall rotation): D_w = b1 dv^2 + b2 (psi - Omega_w)^2',
      Dw.subs({chi: 1, n: 0}) - (b1 * dv**2 + b2 * (psi_.subs({chi: 1, n: 0}) - Omw)**2), 'a')
# sign ambiguity: written with m_n = b2 (psi - psi_w), D_w = b1 dv^2 + m^2/b2 + n m (omega - 2 Omega_w)
Dw2 = (Dw.subs(chi, 1 - 2 * n))
check('chi=1-2n: D_w = b1 dv^2 + m^2/b2 + n m (omega - 2 Omega_w)',
      Dw2 - (b1 * dv**2 + mn**2 / b2 + n * mn * (om - 2 * Omw)), 'a')
X = sp.symbols('X', real=True)               # X = omega - 2 Omega_w
fm = mn**2 / b2 + n * mn * X
mstar = sp.solve(sp.diff(fm, mn), mn)[0]          # stationary point; d2f/dm2 = 2/b2 > 0 -> minimum
check('d2/dm2 [m^2/b2 + n m X] = 2/b2 > 0', sp.diff(fm, mn, 2) - 2 / b2, 'a')
Dmin = fm.subs(mn, mstar)
print('   min_m [m^2/b2 + n m X] =', sp.simplify(Dmin), ' at m =', mstar,
      '  (< 0 for every X != 0, n != 0 -> sign indefinite)')
check('min_m [m^2/b2 + n m X] = -b2 n^2 X^2/4', Dmin + b2 * n**2 * X**2 / 4, 'a')
# Dimensionless wall terms (Eq. (28) generalised) with chi = 1-2n
T1, dp1, w1, Tk, dpk, wk, ls1i, ls1o, ls2i, ls2o, kap, g, mu = sp.symbols(
    'T1 dpsi1 om1 Tk dpsik omk lambda_s1i lambda_s1o lambda_s2i lambda_s2o kappa g mu', real=True)
Din_general = ls1i * T1**2 + g * (ls2i * dp1**2 + dp1 * (chi + n * w1 - 1))
Dout_general = kap * (ls1o * Tk**2 + g * (ls2o * dpk**2 - dpk * (chi * mu + n * wk - mu)))
check('dimensionless inner: g dpsi1 (chi + n om1 - 1) = g n dpsi1 (om1 - 2)  [chi=1-2n]',
      Din_general.subs(chi, 1 - 2 * n) - (ls1i * T1**2 + g * ls2i * dp1**2 + g * n * dp1 * (w1 - 2)), 'a')
check('dimensionless outer: -g dpsik (chi mu + n omk - mu) = -g n dpsik (omk - 2 mu)',
      Dout_general.subs(chi, 1 - 2 * n) - kap * (ls1o * Tk**2 + g * ls2o * dpk**2 - g * n * dpk * (wk - 2 * mu)), 'a')

# Numerical example (chi = 1/2, n = 1/4; outer cylinder at rest): a set with negative outer-wall dissipation
print('   Numerical example (WallConditionSolution, equal wall slip lengths; grid kap x Dm x lm x ls1 x ls2 = 3x4x3x5x5):')
best = None
for kp_ in [1.25, 2.0, 4.0]:
    for Dm_ in [0.1, 0.5, 2.0, 10.0]:
        for lm_ in [0.5, 2.0, 10.0]:
            for ls1v in [0.0, 0.01, 0.1, 1.0, 10.0]:
                for ls2v in [0.0, 0.01, 0.05, 0.5, 5.0]:
                    cc, nn = 0.5, 0.25
                    s = WallConditionSolution(kap=kp_, Dm=Dm_, lm=lm_, ls1=ls1v, ls2=ls2v, chi=cc, n=nn, om2=0.0)
                    gg = Dm_ / lm_**2
                    Tk_, dpk_, wk_ = s.T(kp_)[0], s.dpsi(kp_)[0], s.om(kp_)[0]
                    # D_out = kap{ ls1 Tk^2 + g[ ls2 dpk^2 - n dpk (omk - 2 mu) ] }  (chi = 1-2n, mu = 0)
                    Dout = kp_ * (ls1v * Tk_**2 + gg * (ls2v * dpk_**2 - nn * dpk_ * wk_))
                    P = -s.G_closed()
                    if best is None or Dout / P < best[0]:
                        best = (Dout / P, kp_, Dm_, lm_, ls1v, ls2v, Dout, P)
print(f'   (chi=1/2, n=1/4), mu=0, 900 sets: smallest D_out/P_motor = {best[0]:.6e} (kap={best[1]}, Dm={best[2]}, '
      f'lm={best[3]}, ls1={best[4]}, ls2={best[5]}; D_out={best[6]:.6e}, P={best[7]:.6e})  -> negative: {best[0] < 0}')

# ======================================================================================
print('')
print('=' * 100)
print('(b) n = 1/2, chi = 0: exact solution, m_rz = 0, torque, uniqueness')
print('=' * 100)
r = sp.Symbol('rbar', positive=True)
Dm, lm = sp.symbols('Delta_m lambda_m', positive=True)
a1, a2 = sp.symbols('a_1 a_2')
a = Dm / (1 + Dm)
vh = a1 * r + a2 / r
omh = sp.diff(r * vh, r) / r
psih = omh / 2
N1 = sp.diff(sp.diff(r * vh, r) / r, r) - a * sp.diff(psih, r)                      # Eq. (13a)
N2 = sp.diff(psih, r, 2) + sp.diff(psih, r) / r + lm**2 * omh - 2 * lm**2 * psih    # Eq. (13b)
check('Eq. (13a) residual, psi = om/2, v = a1 r + a2/r', N1, 'b')
check('Eq. (13b) residual', N2, 'b')
check("psi' = 0  (m_rz = g psi' = 0)", sp.diff(psih, r), 'b')
# chi = 0, n = 1/2: psi - om/2 -/+ ls2 psi' = 0 (inner: right-hand side chi = 0; outer: chi mu = 0)
check('inner wall residual of the microrotation condition, every ls2_i', (psih - omh / 2 - ls2i * sp.diff(psih, r)).subs(r, 1), 'b')
check('outer wall residual of the microrotation condition, every ls2_o and every mu',
      (psih - omh / 2 + ls2o * sp.diff(psih, r)).subs(r, kap), 'b')
Th = (1 + Dm) * sp.diff(vh, r) - vh / r - Dm * psih
check("T = (1 + Dm/2)(v' - v/r)   [viscosity mu_v + kappa_v/2]", Th - (1 + Dm / 2) * (sp.diff(vh, r) - vh / r), 'b')
Gh = r**2 * Th + Dm / lm**2 * r * sp.diff(psih, r)
check('G = -(2 + Dm) a2 (every r)', Gh + (2 + Dm) * a2, 'b')
# velocity conditions: v(1) - ls1i T(1) = 1 ; v(kap) + ls1o T(kap) = mu kap
e1 = (vh - 1 - ls1i * Th).subs(r, 1)
e2 = (vh + ls1o * Th - mu * kap).subs(r, kap)
sol = sp.solve([e1, e2], [a1, a2], dict=True)[0]
Gsol = (-(2 + Dm) * a2).subs(sol)
Gform = -(1 - mu) / ((kap**2 - 1) / ((2 + Dm) * kap**2) + ls1i + ls1o / kap**3)
check('G = -(1-mu)/[(kap^2-1)/((2+Dm)kap^2) + ls1i + ls1o/kap^3]  (Eq. (24) for mu = 0)', Gsol - Gform, 'b')
print('   a1 =', sp.factor(sol[a1]))
print('   a2 =', sp.factor(sol[a2]))
# Uniqueness (n = 1/2): phi = psi - om/2 ; first integral om = C1 + a psi
C1s = sp.Symbol('C1')
P = sp.Function('P')
psiF = P(r)
omF = C1s + a * psiF
phi = psiF - omF / 2
# Eq. (13b): psi'' + psi'/r + lm^2 (om - 2 psi) = 0  ->  phi'' + phi'/r - q^2 phi = 0 , q^2 = lm^2 (2 - a)
q2 = lm**2 * (2 - a)
E28 = sp.diff(psiF, r, 2) + sp.diff(psiF, r) / r + lm**2 * (omF - 2 * psiF)
Ephi = sp.diff(phi, r, 2) + sp.diff(phi, r) / r - q2 * phi
check("(1 - a/2) * Eq.(13b) = phi'' + phi'/r - q^2 phi", (1 - a / 2) * E28 - Ephi, 'b')
check("phi' = (1 - a/2) psi'", sp.diff(phi, r) - (1 - a / 2) * sp.diff(psiF, r), 'b')
check('q^2 = lm^2 (2 - a) = lm^2 (2+Dm)/(1+Dm)', q2 - lm**2 * (2 + Dm) / (1 + Dm), 'b')
# energy: d/dr (r phi phi') = r (phi'^2 + q^2 phi^2) + r phi * Ephi
Ph = sp.Function('Phi')(r)
check("d/dr(r phi phi') = r(phi'^2 + q^2 phi^2) + r phi (phi'' + phi'/r - q^2 phi)",
      sp.diff(r * Ph * sp.diff(Ph, r), r) - (r * (sp.diff(Ph, r)**2 + q2 * Ph**2)
                                              + r * Ph * (sp.diff(Ph, r, 2) + sp.diff(Ph, r) / r - q2 * Ph)), 'b')
# boundary: phi(1) = lt_i phi'(1), phi(kap) = -lt_o phi'(kap), lt = ls2/(1 - a/2) >= 0
lti, lto, d1, dk = sp.symbols('lt_i lt_o d1 dk', real=True)
boundary = (kap * (-lto * dk) * dk) - (lti * d1 * d1)
check("[r phi phi']_1^kap = -(kap lt_o phi'(kap)^2 + lt_i phi'(1)^2) <= 0", boundary + kap * lto * dk**2 + lti * d1**2, 'b')
print("   => int (phi'^2 + q^2 phi^2) r dr = boundary term <= 0  =>  phi = 0  =>  psi = om/2 everywhere;")
print("      om = C1 + a psi  =>  psi (1 - a/2) = C1/2  =>  psi constant, psi' = 0, m_rz = 0 (every velocity condition, every mu).")

# Numerical confirmation: 20 random sets, four separate slip lengths, mu in {0, 0.5, 0.9, -1}
print('   Numerical confirmation (20 random sets; solver: WallConditionSolution row structure, four separate slip lengths):')


def solve_four_slip_general(kap_, Dm_, lm_, l1i, l1o, l2i, l2o, chi_, n_, mu_):
    """General (chi, n), separate wall slip lengths, outer rotation ratio mu_. WallConditionSolution.rows is used."""
    s = WallConditionSolution.__new__(WallConditionSolution)
    s.kap, s.Dm, s.lm = kap_, Dm_, lm_
    s.a = Dm_ / (1 + Dm_)
    s.q = lm_ * np.sqrt((2 + Dm_) / (1 + Dm_))
    s.c0 = (1 + Dm_) / (2 + Dm_)
    V1, Vp1, P1, Pp1, T1_, W1 = [x[0] for x in s.rows(1.0)]
    Vk, Vpk, Pk, Ppk, Tk_, Wk = [x[0] for x in s.rows(kap_)]
    M = np.vstack([V1 - l1i * T1_, Vk + l1o * Tk_, P1 - n_ * W1 - l2i * Pp1, Pk - n_ * Wk + l2o * Ppk])
    bb = np.array([1.0, mu_ * kap_, chi_, chi_ * mu_])
    s.M, s.b = M, bb
    s.cond = np.linalg.cond(M)
    s.Cs = np.linalg.solve(M, bb)
    return s


rng = np.random.default_rng(20261002)
maxdp, maxdG, maxpsi_om = 0.0, 0.0, 0.0
mus = [0.0, 0.5, 0.9, -1.0]
print(f'   {"#":>3s} {"kap":>6s} {"Dm":>8s} {"lm":>7s} {"ls1i":>9s} {"ls1o":>9s} {"ls2i":>9s} {"ls2o":>9s} {"mu":>5s} '
      f'{"max|dpsi|":>10s} {"|G-Gform|/|G|":>13s} {"cond":>9s}')
for k in range(20):
    kap_ = float(rng.uniform(1.1, 4.0))
    Dm_ = float(10**rng.uniform(-2, 1))
    lm_ = float(10**rng.uniform(np.log10(0.5), np.log10(30)))
    ls = [float(10**rng.uniform(-3, 2)) for _ in range(4)]
    if k % 5 == 0:
        ls[k % 4] = 0.0
    mu_ = mus[k % 4]
    s = solve_four_slip_general(kap_, Dm_, lm_, ls[0], ls[1], ls[2], ls[3], 0.0, 0.5, mu_)
    rr = np.linspace(1.0, kap_, 201)
    dp = np.max(np.abs(s.rows(rr)[3] @ s.Cs))
    ps = s.rows(rr)[2] @ s.Cs
    oo = s.rows(rr)[5] @ s.Cs
    Gk = -(2 + Dm_) * s.Cs[3]
    Gf = -(1 - mu_) / ((kap_**2 - 1) / ((2 + Dm_) * kap_**2) + ls[0] + ls[1] / kap_**3)
    dG = abs(Gk - Gf) / max(abs(Gf), 1e-300) if mu_ != 1 else abs(Gk)
    maxdp = max(maxdp, dp)
    maxdG = max(maxdG, dG)
    maxpsi_om = max(maxpsi_om, np.max(np.abs(ps - oo / 2)))
    print(f'   {k + 1:3d} {kap_:6.3f} {Dm_:8.4f} {lm_:7.3f} {ls[0]:9.3e} {ls[1]:9.3e} {ls[2]:9.3e} {ls[3]:9.3e} '
          f'{mu_:5.1f} {dp:10.2e} {dG:13.2e} {s.cond:9.2e}')
num_check("n=1/2: max |psi'| (20 sets, 201 points)", maxdp, 1e-12, 'b')
num_check('n=1/2: max |psi - om/2|', maxpsi_om, 1e-12, 'b')
num_check('n=1/2: max |G - G_formula|/|G|', maxdG, 1e-12, 'b')

# ======================================================================================
print('')
print('=' * 100)
print('(c) Rigid co-rotation (v = Omega r, psi = Omega) and torque')
print('=' * 100)
q = sp.Symbol('q', positive=True)
c0 = (1 + Dm) / (2 + Dm)
x = q * r
I0, I1, K0, K1 = (lambda s_: sp.besseli(0, s_), lambda s_: sp.besseli(1, s_),
                  lambda s_: sp.besselk(0, s_), lambda s_: sp.besselk(1, s_))
Vrow = [c0 * r, a / q * I1(x), -a / q * K1(x), 1 / r]
Prow = [c0, I0(x), K0(x), 0]
Pprow = [sp.Integer(0), q * I1(x), -q * K1(x), sp.Integer(0)]
Vprow = [sp.diff(e, r) for e in Vrow]
Trow = [(1 + Dm) * Vprow[i] - Vrow[i] / r - Dm * Prow[i] for i in range(4)]
Wrow = [Vprow[i] + Vrow[i] / r for i in range(4)]
Crig = [1 / c0, 0, 0, 0]                    # v = r, psi = 1  <=>  C = e1/c0
dot = lambda row, C: sum(row[i] * C[i] for i in range(4))
check('C = e1/c0: v = r', dot(Vrow, Crig) - r, 'c')
check('C = e1/c0: psi = 1', dot(Prow, Crig) - 1, 'c')
check('C = e1/c0: T = 0', dot(Trow, Crig), 'c')
check("C = e1/c0: psi' = 0", dot(Pprow, Crig), 'c')
row1 = [Vrow[i] - ls1i * Trow[i] for i in range(4)]
row2 = [Vrow[i] + ls1o * Trow[i] for i in range(4)]
row3 = [Prow[i] - n * Wrow[i] - ls2i * Pprow[i] for i in range(4)]
row4 = [Prow[i] - n * Wrow[i] + ls2o * Pprow[i] for i in range(4)]
# mu = 1: b = (1, kap, chi, chi)
check('row 1 (r=1): M1.C - 1 = 0', dot(row1, Crig).subs(r, 1) - 1, 'c')
check('row 2 (r=kap): M2.C - kap = 0', dot(row2, Crig).subs(r, kap) - kap, 'c')
check('row 3 (r=1): M3.C - chi = 1 - 2n - chi', (dot(row3, Crig).subs(r, 1) - chi) - (1 - 2 * n - chi), 'c')
check('row 4 (r=kap): M4.C - chi = 1 - 2n - chi', (dot(row4, Crig).subs(r, kap) - chi) - (1 - 2 * n - chi), 'c')
check('rigid solution has C4 = 0 => G = -(2+Dm) C4 = 0', Crig[3], 'c')
print('   => for chi = 1-2n rigid rotation solves the problem for every slip length; uniqueness (g, b) => G = 0.')
print('   Numerical (WallConditionSolution, om2 = 1, kap=2, Dm=0.5, lm=2, ls1=0.1, ls2=0.05):')
print('   (Z: zero wall microrotation; S1/4, S1/2: spin conditions; F1/4: chi=1-2n with n=1/4; W: wall rotation)')
for label, cc, nn in [('Z  (0,0)', 0.0, 0.0), ('S1/4 (0,1/4)', 0.0, 0.25), ('S1/2 (0,1/2)', 0.0, 0.5),
                      ('F1/4 (1/2,1/4)', 0.5, 0.25), ('W  (1,0)', 1.0, 0.0)]:
    s = WallConditionSolution(kap=2.0, Dm=0.5, lm=2.0, ls1=0.1, ls2=0.05, chi=cc, n=nn, om2=1.0)
    print(f'     {label:16s} G_co-rotation = {s.G_closed():+.6e}')
    if cc == 1 - 2 * nn:
        num_check(f'co-rotation torque |G|, {label}', abs(s.G_closed()), 1e-12, 'c')

# ======================================================================================
print('')
print('=' * 100)
print('(d) Admissibility: full 3D dissipation function (Eqs. (1)-(2), compressible form of Eringen)')
print('=' * 100)
xx, yy, zz = sp.symbols('x y z', real=True)
crd = [xx, yy, zz]
eps = lambda i, j, k: sp.LeviCivita(i, j, k)
d = lambda i, j: 1 if i == j else 0
rho, muv, kv_, lv, al, be, ga = sp.symbols('rho mu_v kappa_v lambda_v alpha_v beta_v gamma_v', real=True)
# Power (stress power) density: from multiplying the balance equations by v_l, w_l
#   P = t_kl a_kl + m_kl b_lk       (b_lk = w_l,k; m_kl: first index is the normal)
# First this power expression is verified in general with Cartesian fields (v, w general functions):
fx = [sp.Function(f'v{i}')(xx, yy, zz) for i in range(3)]
fw = [sp.Function(f'w{i}')(xx, yy, zz) for i in range(3)]
Tg = [[sp.Function(f't{k}{l}')(xx, yy, zz) for l in range(3)] for k in range(3)]
Mg = [[sp.Function(f'm{k}{l}')(xx, yy, zz) for l in range(3)] for k in range(3)]
lhs = (sum(fx[l] * sum(sp.diff(Tg[k][l], crd[k]) for k in range(3)) for l in range(3))
       + sum(fw[l] * (sum(sp.diff(Mg[k][l], crd[k]) for k in range(3))
                      + sum(eps(l, m, nn_) * Tg[m][nn_] for m in range(3) for nn_ in range(3))) for l in range(3)))
flux = sum(sp.diff(sum(Tg[k][l] * fx[l] + Mg[k][l] * fw[l] for l in range(3)), crd[k]) for k in range(3))
ag = [[sp.diff(fx[l], crd[k]) + sum(eps(l, k, m) * fw[m] for m in range(3)) for l in range(3)] for k in range(3)]
Pw = (sum(Tg[k][l] * ag[k][l] for k in range(3) for l in range(3))
      + sum(Mg[k][l] * sp.diff(fw[l], crd[k]) for k in range(3) for l in range(3)))
check('v.(div t) + w.(div m + eps:t) = div(flux) - [t:a + m_kl b_lk]', lhs - (flux - Pw), 'd')
# Quadratic form: independent variables a_kl (9), W_lk = w_l,k (9)
aS = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'a_{i}{j}', real=True))
WS = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f'W_{i}{j}', real=True))     # W_ij = w_i,j  (b_kl = W_kl)
trAS = aS.trace()
trBS = WS.trace()
td = sp.Matrix(3, 3, lambda k, l: (lv * trAS) * d(k, l) + (muv + kv_) * aS[k, l] + muv * aS[l, k])
md = sp.Matrix(3, 3, lambda k, l: al * trBS * d(k, l) + be * WS[k, l] + ga * WS[l, k])
Dfun = (sum(td[k, l] * aS[k, l] for k in range(3) for l in range(3))
        + sum(md[k, l] * WS[l, k] for k in range(3) for l in range(3)))
# balance part: -p delta_kl (power -p tr a; 0 in incompressible flow)
xs = list(aS) + list(WS)
H = sp.hessian(Dfun, xs)
check('D = (1/2) x^T H x (pure quadratic form)', Dfun - (sp.Matrix(xs).T * H * sp.Matrix(xs))[0] / 2, 'd')


def tensor_basis():
    E = lambda i, j: sp.Matrix(3, 3, lambda p, s_: 1 if (p, s_) == (i, j) else 0)
    tb, names = [], []
    for (i, j) in [(0, 1), (0, 2), (1, 2)]:
        tb.append((E(i, j) + E(j, i)) / sp.sqrt(2)); names.append(f'sym{i}{j}')
    tb.append((E(0, 0) - E(1, 1)) / sp.sqrt(2)); names.append('dev1')
    tb.append((E(0, 0) + E(1, 1) - 2 * E(2, 2)) / sp.sqrt(6)); names.append('dev2')
    for (i, j) in [(0, 1), (0, 2), (1, 2)]:
        tb.append((E(i, j) - E(j, i)) / sp.sqrt(2)); names.append(f'skw{i}{j}')
    tb.append((E(0, 0) + E(1, 1) + E(2, 2)) / sp.sqrt(3)); names.append('trace')
    return [list(t) for t in tb], names


tb, tensor_names = tensor_basis()
Q = sp.zeros(18, 18)
for c, t in enumerate(tb):
    for i in range(9):
        Q[i, c] = t[i]
        Q[9 + i, 9 + c] = t[i]
var_names = ['a.' + s_ for s_ in tensor_names] + ['W.' + s_ for s_ in tensor_names]
check('Q orthonormal: Q^T Q = I', sum((Q.T * Q - sp.eye(18)).applyfunc(lambda e: e**2)), 'd')
Hp = (Q.T * H * Q).applyfunc(sp.simplify)
# components
neighbours = {i: {j for j in range(18) if Hp[i, j] != 0} for i in range(18)}
visited, blocks = set(), []
for i in range(18):
    if i in visited:
        continue
    stack, blk = [i], set()
    while stack:
        u = stack.pop()
        if u in blk:
            continue
        blk.add(u)
        stack.extend(neighbours[u] - blk)
    visited |= blk
    blocks.append(sorted(blk))
conditions = set()
print('   Blocks of H in the orthonormal basis (a: sym-dev 5, skew 3, trace 1; W = grad w likewise):')
for blk in blocks:
    Mb = Hp.extract(blk, blk)
    eig = [sp.factor(e) for e in Mb.eigenvals().keys()]
    if len(blk) == 1:
        print(f'     {var_names[blk[0]]:10s}: H = {sp.factor(Mb[0, 0])}')
        conditions.add(sp.factor(Mb[0, 0] / 2) if Mb[0, 0] != 0 else 0)
    else:
        minors = [sp.factor(Mb[0, 0]), sp.factor(Mb[1, 1]), sp.factor(Mb.det())] if len(blk) == 2 else [sp.factor(Mb.det())]
        print(f'     {", ".join(var_names[b_] for b_ in blk):22s}: H = {Mb.tolist()} ; eigenvalues: {eig} ; leading minors: {minors}')
        for m_ in minors:
            conditions.add(m_)
print('   Necessary and sufficient for positive semi-definiteness (every block, all leading minors >= 0):')
for c_ in sorted(conditions, key=str):
    print(f'     {c_} >= 0')
# Compare with the expected list of conditions
expected = {
    '2mu+kappa (sym-dev a)': 2 * muv + kv_,
    'kappa (skew a)': kv_,
    '3lambda+2mu+kappa (trace a; compressible)': 3 * lv + 2 * muv + kv_,
    'beta+gamma (sym-dev W)': be + ga,
    'gamma-beta (skew W)': ga - be,
    '3alpha+beta+gamma (trace W)': 3 * al + be + ga,
}
for k_, v_ in expected.items():
    found = any(sp.simplify(c_ - v_) == 0 or sp.simplify(c_ - 2 * v_) == 0 or sp.simplify(c_ - 4 * v_) == 0 for c_ in conditions
                if c_ != 0)
    print(f'     expected {k_:45s} in the list: {found}')
# The part that is active in this flow
Vv, Vp, Ps, Psp, rS = sp.symbols('v vp psi psip r_', real=True)
flow = {s_: 0 for s_ in xs}
flow.update({aS[0, 1]: Vp - Ps, aS[1, 0]: -Vv / rS + Ps, WS[2, 0]: Psp})
Dflow = Dfun.subs(flow)
gd = Vp - Vv / rS
omg = Vp + Vv / rS
check("in the flow D = (mu+kappa/2) gdot^2 + 2 kappa (om/2 - psi)^2 + gamma psi'^2  (Sect. 2, Eq. (27))",
      Dflow - ((muv + kv_ / 2) * gd**2 + 2 * kv_ * (omg / 2 - Ps)**2 + ga * Psp**2), 'd')
print('   => Active conditions in this flow: 2mu_v+kappa_v >= 0, kappa_v >= 0, gamma_v >= 0 (only W_zr: (beta+gamma)/2+(gamma-beta)/2 = gamma).')
print('      Inactive: lambda_v (tr a = 0), alpha_v (tr b = div w = 0), beta_v (alone).')
# Units
print('   Units (base: N, m, s):')
Nn_, m_, s_ = sp.symbols('N m s', positive=True)
Pa = Nn_ / m_**2
unit = {'m_kl (N m^-1)': Nn_ / m_, 'b_kl = grad w (s^-1 m^-1)': 1 / (s_ * m_)}
gam_u = unit['m_kl (N m^-1)'] / unit['b_kl = grad w (s^-1 m^-1)']
print(f'     alpha_v, beta_v, gamma_v: {sp.simplify(gam_u)}   (N s)')
Rb = m_
check('lambda_m^2 = kappa_v R^2/gamma_v dimensionless', (Pa * s_) * Rb**2 / gam_u - 1, 'd')
check('lambda_s2 = gamma_v/(beta_2 R) dimensionless, beta_2 = N s m^-1', gam_u / ((Nn_ * s_ / m_) * Rb) - 1, 'd')
check('lambda_s1 = mu_v/(beta_1 R) dimensionless, beta_1 = Pa s m^-1', (Pa * s_) / ((Pa * s_ / m_) * Rb) - 1, 'd')
check('g = gamma_v/(mu_v R^2) dimensionless', gam_u / ((Pa * s_) * Rb**2) - 1, 'd')

# ======================================================================================
print('')
print('=' * 100)
print('(e) Uniqueness (wall-rotation condition, chi = 1, n = 0) and null space')
print('=' * 100)
# Power balance, Eq. (27), with both walls at rest (homogeneous problem): 0 = int Phi r dr + D_in + D_out
v1, p1, vk, pk = sp.symbols('v1 psi1 vk psik', real=True)
vol = kap * (Tk * vk + g * pk * dpk) - (T1 * v1 + g * p1 * dp1)        # int Phi r dr
P_motor = 0                                                              # both walls at rest
D_in = T1 * (v1 - 0) + g * dp1 * (p1 - 0)
D_out = kap * (-Tk * (vk - 0) - g * dpk * (pk - 0))
check('homogeneous: P_motor - int(Phi r) - D_in - D_out = 0 (identity, G1 = Gk)', P_motor - vol - D_in - D_out, 'e')
subh = {v1: ls1i * T1, vk: -ls1o * Tk, p1: ls2i * dp1, pk: -ls2o * dpk}
check('wall rotation, b = 0: D_in = ls1i T1^2 + g ls2i dpsi1^2', D_in.subs(subh) - (ls1i * T1**2 + g * ls2i * dp1**2), 'e')
check('wall rotation, b = 0: D_out = kap (ls1o Tk^2 + g ls2o dpsik^2)', D_out.subs(subh) - kap * (ls1o * Tk**2 + g * ls2o * dpk**2), 'e')
print("   => 0 = int Phi r dr + (sum of squares), Phi >= 0 (Eq. (27))  =>  Phi = 0  =>  gdot = 0, psi = om/2, psi' = 0")
Vg = sp.Function('Vg')(r)
gdot = r * sp.diff(Vg / r, r)
solv = sp.dsolve(sp.Eq(gdot, 0), Vg)
print('     gdot = 0 =>', solv)
check('gdot = 0 => v = c r', sp.simplify(solv.rhs.diff(r, 2)), 'e')
cc_ = sp.Symbol('c')
vr_ = cc_ * r
check('psi = om/2 = c', sp.diff(r * vr_, r) / r / 2 - cc_, 'e')
check('T = 0 in rigid rotation', ((1 + Dm) * sp.diff(vr_, r) - vr_ / r - Dm * cc_), 'e')
print('     Velocity row at r=1: v(1) - ls1i T(1) = c = 0 (b = 0)  => c = 0 if ls1i is finite; likewise for finite ls1o, ls2i or ls2o.')
print('   => If at least one slip length is finite the only solution of the homogeneous problem is zero; M is non-singular; system (19) has a unique solution.')
# all slip lengths infinite: rows are divided by lambda -> M_inf = (-T(1); T(kap); -Psi'(1); Psi'(kap))
Minf = sp.Matrix([[-Trow[i].subs(r, 1) for i in range(4)], [Trow[i].subs(r, kap) for i in range(4)],
                  [-Pprow[i].subs(r, 1) for i in range(4)], [Pprow[i].subs(r, kap) for i in range(4)]])
check('M_inf e1 = 0  (rigid rotation in the null space)', sum(e**2 for e in (Minf * sp.Matrix([1, 0, 0, 0]))), 'e')
check('det M_inf = 0', Minf.det(), 'e')
# rank 3: a 3x3 minor of the submatrix of columns 2-4 is numerically non-zero
sub_cols = Minf[:, 1:]
minors3 = [sub_cols.extract([0, 2, 3], [0, 1, 2]).det(), sub_cols.extract([1, 2, 3], [0, 1, 2]).det(),
           sub_cols.extract([0, 1, 2], [0, 1, 2]).det()]
example = {Dm: sp.Rational(1, 2), kap: 2, q: 2 * sp.sqrt(sp.Rational(5, 3))}
minor_values = [sp.N(m__.subs(example), 20) for m__ in minors3]
print('   M_inf, columns 2-4, 3x3 minors (kap=2, Dm=0.5, lm=2):', [sp.N(v__, 12) for v__ in minor_values])
num_check('rank M_inf = 3: 1/max|3x3 minor|', float(1 / max(abs(v__) for v__ in minor_values)), 1e3, 'e')
print('   => With all four slip lengths infinite the null space is the rigid rotation (vbar = c rbar, psibar = c); c and G are')
print('      determined by the ratio of the slip conductances (unique for large finite slip, undetermined in the limit).')
# numerical: smallest singular value / condition number of M for random finite sets
smin = np.inf
for k in range(2000):
    kap_ = float(rng.uniform(1.1, 4.0)); Dm_ = float(10**rng.uniform(-2, 1)); lm_ = float(10**rng.uniform(np.log10(0.5), np.log10(30)))
    ls = [float(10**rng.uniform(-3, 2)) for _ in range(4)]
    s = solve_four_slip_general(kap_, Dm_, lm_, ls[0], ls[1], ls[2], ls[3], 1.0, 0.0, 0.0)
    sv = np.linalg.svd(s.M, compute_uv=False)
    smin = min(smin, sv[-1] / sv[0])
print(f'   Numerical: 2000 random finite sets (wall rotation), min sigma_min/sigma_max(M) = {smin:.3e} (> 0: non-singular)')

# ======================================================================================
print('')
print('=' * 100)
n_sym = sum(1 for s_ in results if not s_[2].startswith('identical'))
n_num = sum(1 for s_ in numerical if not s_[4])
print(f'Total symbolic checks: {len(results)}, differences found: {n_sym}')
for b_ in 'abcde':
    ks = [s_ for s_ in results if s_[0] == b_]
    print(f'   ({b_}) {len(ks)} checks, differences: {sum(1 for s_ in ks if not s_[2].startswith("identical"))}')
print(f'Total numerical checks: {len(numerical)}, above threshold: {n_num}')
print(f'Time: {time.time() - T0:.1f} s')
