"""Independent SymPy check of the field equations: constitutive equations in index notation, stress and couple-stress components (7) for the azimuthal flow (6), balance equations (4)-(5), (9) and the reduced equations (13).

Paper items: Eqs. (1)-(2), Eqs. (3)-(5), Eq. (6), Eq. (7), Eq. (8), Eq. (9), Eqs. (13) (Sect. 2, Sect. 3.2, Sect. 3.3)

The Eringen constitutive equations (deformation rates, stress, couple stress; Eqs. (1)-(2)) are written in
Cartesian index notation for the fields v = v(r) e_theta, w = psi(r) e_z, p = p(r). The stress components, the
balance equations (linear momentum, angular momentum) and the divergence form are computed directly.
Because of the axial symmetry, the derivatives are evaluated after differentiation at the point theta = 0
(y = 0, x = r), where e_r = e_x, e_theta = e_y, e_z = e_z.
The results are compared with the stress components (7), the theta- and r-momentum equations, the angular
momentum equation, the divergence form (9) and the dissipation function of Eqs. (8), (27).
"Identical" is printed only if simplify(difference) == 0.

Run: python scripts/check_symbolic_field_equations.py
"""
import sympy as sp

x, y, z = sp.symbols('x y z', real=True)
r = sp.symbols('r', positive=True)
mu, kv, al, be, ga, rho = sp.symbols('mu_v kappa_v alpha_v beta_v gamma_v rho', real=True)
V, Psi, P = [sp.Function(n) for n in ('v', 'psi', 'p')]
R = sp.sqrt(x**2 + y**2)
X = (x, y, z)

vel = [-y / R * V(R), x / R * V(R), 0]
nv = [0, 0, Psi(R)]
pi = P(R)
eps = sp.LeviCivita
d = lambda f, k: sp.diff(f, X[k])

# Eq. (1): a_kl = v_{l,k} + eps_lkm w_m ,  b_kl = w_{k,l}
a = [[d(vel[l], k) + sum(eps(l, k, m) * nv[m] for m in range(3)) for l in range(3)] for k in range(3)]
b = [[d(nv[k], l) for l in range(3)] for k in range(3)]
brr = sum(b[i][i] for i in range(3))
# Eq. (2): stress and couple stress (incompressible flow)
t = [[-pi * sp.KroneckerDelta(k, l) + (mu + kv) * a[k][l] + mu * a[l][k]
      for l in range(3)] for k in range(3)]
m = [[al * brr * sp.KroneckerDelta(k, l) + be * b[k][l] + ga * b[l][k] for l in range(3)] for k in range(3)]

# balance equations (steady; material derivative = v.grad)
conv = lambda f: sum(vel[k] * d(f, k) for k in range(3))
lin = [sum(d(t[k][l], k) for k in range(3)) - rho * conv(vel[l]) for l in range(3)]
ang = [sum(d(m[k][l], k) for k in range(3)) + sum(eps(l, mm, n) * t[mm][n] for mm in range(3) for n in range(3))
       for l in range(3)]
divv = sum(d(vel[k], k) for k in range(3))
Dnu_vec = [conv(nv[i]) for i in range(3)]


def at0(e):
    """Reduce to the point theta=0: y=0, x=r."""
    e = sp.sympify(e).subs(y, 0)
    e = e.subs(x, r)
    return sp.simplify(e.doit())


vr, psr, pr = V(r), Psi(r), P(r)
dvr, dpsr = sp.diff(vr, r), sp.diff(psr, r)
results = []


def check(name, expression, reference):
    diff = sp.simplify(sp.expand(at0(expression) - reference))
    status = 'identical (0)' if diff == 0 else f'DIFFERENCE: {diff}'
    results.append((name, status))
    print(f'{name:45s} {status}')


print('--- Continuity and inertia ---')
check('div v = 0 (Eq. (3))', divv, 0)
check('D w/Dt = 0 (x)', Dnu_vec[0], 0)
check('D w/Dt = 0 (y)', Dnu_vec[1], 0)
print('--- Constitutive components (theta=0: r->x, theta->y) ---')
check('t_rtheta (Eq. (7))', t[0][1], (mu + kv) * dvr - mu * vr / r - kv * psr)
check('t_thetar (Eq. (7))', t[1][0], mu * dvr - (mu + kv) * vr / r + kv * psr)
check('t_rr', t[0][0], -pr)
check('t_thth', t[1][1], -pr)
check('t_zz', t[2][2], -pr)
check('t_rz = 0', t[0][2], 0)
check('m_rz (Eq. (7))', m[0][2], ga * dpsr)
check('m_zr', m[2][0], be * dpsr)
check('m_thetaz = m_ztheta = 0', m[1][2]**2 + m[2][1]**2, 0)
check('couple traction on a cylinder (n = e_r): m_rr = m_rtheta = 0 (only m_rz acts, Eq. (10))',
      m[0][0]**2 + m[0][1]**2, 0)
print('--- Balance equations ---')
# theta-momentum (y component)
check('linear momentum theta (Eq. (4))', lin[1],
      (mu + kv) * sp.diff(sp.diff(r * vr, r) / r, r) - kv * dpsr)
# r-momentum: -p' + rho v^2/r = 0 <=> radial momentum equation
check('linear momentum r (pressure)', lin[0], -sp.diff(pr, r) + rho * vr**2 / r)
check('linear momentum z', lin[2], 0)
check('angular momentum z (Eq. (5))', ang[2],
      ga * sp.diff(r * dpsr, r) / r + kv * sp.diff(r * vr, r) / r - 2 * kv * psr)
check('angular momentum x (r-component)', ang[0], 0)
check('angular momentum y (theta-component)', ang[1], 0)

print('--- Divergence form and torque invariant (Eq. (9)) ---')
trt = (mu + kv) * dvr - mu * vr / r - kv * psr
ttr = mu * dvr - (mu + kv) * vr / r + kv * psr
mrz = ga * dpsr
div1 = sp.diff(trt, r) + (trt + ttr) / r
div2 = sp.diff(r * mrz, r) / r + trt - ttr
check('theta-momentum balance (div form) = Eq. (4)', div1 + 0 * x,
      (mu + kv) * sp.diff(sp.diff(r * vr, r) / r, r) - kv * dpsr)
check('z angular-momentum balance (div form) = Eq. (5)', div2 + 0 * x,
      ga * sp.diff(r * dpsr, r) / r + kv * sp.diff(r * vr, r) / r - 2 * kv * psr)
Gamma = r**2 * trt + r * mrz
check('d/dr(r^2 t_rth + r m_rz) = r^2 div1 + r div2', sp.diff(Gamma, r) + 0 * x, r**2 * div1 + r * div2)

print('--- Energy: power-flux divergence = dissipation (when the balances hold) ---')
flux = r * (trt * vr + mrz * psr)
Phi = trt * (dvr - psr) + ttr * (-vr / r + psr) + ga * dpsr**2   # t_kl a_kl + m_kl w_{l,k}
# d/dr flux = r*Phi + r*v*div1 + r*psi*div2  (identity)
check('d(flux)/dr - r Phi - r v div1 - r psi div2', sp.diff(flux, r) - r * Phi - r * vr * div1 - r * psr * div2 + 0 * x, 0)
gdot = r * sp.diff(vr / r, r)
om = sp.diff(r * vr, r) / r
check('Phi = (mu+kv/2) gdot^2 + 2kv(om/2-psi)^2 + ga psi\'^2 (Sect. 2, Eq. (27))', Phi + 0 * x,
      (mu + kv / 2) * gdot**2 + 2 * kv * (om / 2 - psr)**2 + ga * dpsr**2)
check('split of t_rtheta (Eq. (8))', trt + 0 * x, (mu + kv / 2) * gdot + kv * (om / 2 - psr))

n_diff = sum(1 for s in results if not s[1].startswith('identical'))
print(f'\nTotal checks: {len(results)}, differences found: {n_diff}')
