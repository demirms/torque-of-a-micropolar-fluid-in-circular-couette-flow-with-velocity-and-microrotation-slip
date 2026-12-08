"""Check of the slip-sensitivity identity (30) in a second geometry, plane Couette flow with four independent slip lengths.

Paper items: Sect. 3.2 (statement that identity (30) is not specific to circular Couette flow; response-letter check), Eq. (30), Eq. (29)

Plane Couette flow of a micropolar fluid (lower wall at rest, upper wall moving with velocity U, walls do not
rotate), with independent velocity and microrotation slip at the two walls (four slip lengths; the microrotation
slip is measured from the wall rotation = 0). Inertialess, steady.
        Dimensionless (y/H, u/U, w H/U; power unit mu U^2/H): Delta = kappa_v/mu_v, gb = gamma_v/(mu_v H^2),
        l1a = mu/(beta1 H) (lower), l1u (upper), l2a = gamma/(beta2 H) (lower), l2u (upper).
          t   = (1+Delta) u' + Delta w = const (shear stress),  gb w'' - Delta (u' + 2 w) = 0
          lower: u(0) = l1a t,  w(0) = l2a w'(0) ;  upper: u(1) - 1 = -l1u t,  w(1) = -l2u w'(1)
        Identity (general form: dP/db = -(1/mu) int |t|^2 dA, dP/db2 = -(1/gamma) int |m|^2 dA), with the input
        power P = t (force on the upper wall times U):
          dP/dl1a = -t^2, dP/dl1u = -t^2, dP/dl2a = -gb w'(0)^2, dP/dl2u = -gb w'(1)^2.
  (1) Symbolic (sympy): closed form of t and w; the four derivatives minus the right-hand sides are zero for 40
      random rational sets with 50 digits and in exact algebra (E = exp(k) as a separate symbol, sp.cancel).
  (2) Numerical: solve_bvp (tol 1e-10) for 20 random sets (four unequal slip lengths); central-difference
      derivatives (relative step 1e-4) vs the right-hand sides; relative difference <= 1e-6.
  (3) Variational: functional F = int Phi dy + u(0)^2/l1a + (u(1)-1)^2/l1u + gb w(0)^2/l2a + gb w(1)^2/l2u,
      Phi = u'^2 + Delta (u'+w)^2 + Delta w^2 + gb w'^2 >= 0; at the solution F = P (numerical quadrature).
Input: none (independent; Eqs. (1)-(5) of the paper are applied to plane flow).

Run: python scripts/check_symbolic_identity_plane_couette.py
"""
import time
import numpy as np
import sympy as sp
import mpmath as mp
from scipy.integrate import solve_bvp

T0 = time.time()
mp.mp.dps = 50

# ------------------------------------------------------------------ (0) field equations (2)-(5), plane flow
x, y = sp.symbols("x y", real=True)
mu, kv, gv = sp.symbols("mu kappa_v gamma_v", positive=True)
u = sp.Function("u")(y); w = sp.Function("w")(y)
vel = [u, 0, 0]; mic = [0, 0, w]
X = [x, y, sp.Symbol("z")]
eps = sp.LeviCivita
a = [[sp.diff(vel[l], X[k]) + sum(eps(l, k, m) * mic[m] for m in range(3)) for l in range(3)] for k in range(3)]
t = [[(mu + kv) * a[k][l] + mu * a[l][k] for l in range(3)] for k in range(3)]
b = [[sp.diff(mic[k], X[l]) for l in range(3)] for k in range(3)]
mcs = [[gv * b[l][k] for l in range(3)] for k in range(3)]   # beta_v b_kl terms vanish here (b_kl = w_{k,l}: only b_zy)
# linear momentum (x): t_kx,k ; angular momentum (z): m_kz,k + eps_zmn t_mn
momx = sum(sp.diff(t[k][0], X[k]) for k in range(3))
angz = sum(sp.diff(mcs[k][2], X[k]) for k in range(3)) + sum(eps(2, m, n) * t[m][n] for m in range(3) for n in range(3))
print("(0) Plane-flow field equations (paper Eqs. (2), (4), (5), inertialess):")
print("    x-momentum  :", sp.simplify(momx))
print("    z-angular momentum:", sp.simplify(angz))
print("    t_yx =", sp.simplify(t[1][0]), " ; m_yz =", sp.simplify(mcs[1][2]))
ok0 = (sp.simplify(momx - ((mu + kv) * u.diff(y, 2) + kv * w.diff(y))) == 0 and
       sp.simplify(angz - (gv * w.diff(y, 2) - kv * (u.diff(y) + 2 * w))) == 0 and
       sp.simplify(t[1][0] - ((mu + kv) * u.diff(y) + kv * w)) == 0)
print("    identical to the expected form:", ok0)

# ------------------------------------------------------------------ (1) symbolic closed form
D, gb = sp.symbols("Delta gb", positive=True)
l1a, l1u, l2a, l2u = sp.symbols("l1a l1u l2a l2u", nonnegative=True)
T, A, B, C, Y = sp.symbols("T A B C Y")
k = sp.sqrt(D * (2 + D) / ((1 + D) * gb))
W = -T / (2 + D) + A * sp.exp(k * Y) + B * sp.exp(-k * Y)
U = sp.integrate((T - D * W) / (1 + D), Y) + C
Wp = sp.diff(W, Y)
# check: field equations
r1 = sp.simplify((1 + D) * sp.diff(U, Y) + D * W - T)
r2 = sp.simplify(gb * sp.diff(W, Y, 2) - D * (sp.diff(U, Y) + 2 * W))
print("\n(1) Closed-form residuals: t - [(1+D)u' + D w] =", r1, " ; angular =", r2)
# exact algebraic check: E = exp(k) as a separate symbol, gb = D(2+D)/((1+D)k^2); boundary values by hand
t1 = time.time()
E, kk = sp.symbols("E k", positive=True)
W0 = -T / (2 + D) + A + B; W1 = -T / (2 + D) + A * E + B / E
Wp0e = kk * (A - B); Wp1e = kk * (A * E - B / E)
U0 = -D * (A - B) / (kk * (1 + D)) + C
U1 = (T + D * T / (2 + D) - D * (A * E - B / E) / kk) / (1 + D) + C
gbk = D * (2 + D) / ((1 + D) * kk**2)
sole = sp.solve([U0 - l1a * T, U1 - 1 + l1u * T, W0 - l2a * Wp0e, W1 + l2u * Wp1e], [T, A, B, C], dict=True)[0]
Te = sole[T]; w0e = Wp0e.subs(sole); w1e = Wp1e.subs(sole)
zz = [sp.cancel(sp.diff(Te, l1a) + Te**2), sp.cancel(sp.diff(Te, l1u) + Te**2),
      sp.cancel(sp.diff(Te, l2a) + gbk * w0e**2), sp.cancel(sp.diff(Te, l2u) + gbk * w1e**2)]
print(f"    exact algebra (E = e^k symbol, sp.cancel): four differences = {zz}  ({time.time() - t1:.1f} s)")
ok1s = all(z == 0 for z in zz)

# 50-digit check: E = exp(k), gb = D(2+D)/((1+D)k^2) are substituted in the exact solution
kofD = lambda Dv, gv_: mp.sqrt(Dv * (2 + Dv) / ((1 + Dv) * gv_))
args = (D, kk, E, l1a, l1u, l2a, l2u)
fT0 = sp.lambdify(args, Te, "mpmath")
fz = [sp.lambdify(args, sp.diff(Te, s_) - r_, "mpmath") for s_, r_ in
      [(l1a, -Te**2), (l1u, -Te**2), (l2a, -gbk * w0e**2), (l2u, -gbk * w1e**2)]]


def fT(Dv, gv_, a1, a2, a3, a4):
    kv_ = kofD(Dv, gv_)
    return fT0(Dv, kv_, mp.e**kv_, a1, a2, a3, a4)


rng = np.random.default_rng(20261206)
emax = mp.mpf(0)
for i in range(40):
    p = [mp.mpf(int(rng.integers(1, 1000))) / 100 for _ in range(2)] + [mp.mpf(int(rng.integers(0, 1000))) / 1000 for _ in range(4)]
    kv_ = kofD(p[0], p[1]); q = (p[0], kv_, mp.e**kv_) + tuple(p[2:])
    tt = abs(fT0(*q))
    for f_ in fz:
        emax = max(emax, abs(f_(*q)) / max(tt**2, mp.mpf(10)**-30))
print(f"    40 random sets (50 digits, E = e^k): max |dP/dl - right-hand side| / P^2 = {mp.nstr(emax, 3)}")
ok1 = emax < mp.mpf(10)**-40

# ------------------------------------------------------------------ (2) numerical solve_bvp


def solve_plane(Dl, g, la, lu, ma, mu_):
    """y-ODE: z = (u, w, w'); t is the unknown parameter."""
    def f(yy, z, p):
        tt = p[0]
        up = (tt - Dl * z[1]) / (1 + Dl)
        return np.vstack([up, z[2], Dl * (up + 2 * z[1]) / g])

    def bc(za, zb, p):
        tt = p[0]
        return np.array([za[0] - la * tt, zb[0] - 1 + lu * tt, za[1] - ma * za[2], zb[1] + mu_ * zb[2]])
    yy = np.linspace(0, 1, 401)
    z0 = np.vstack([yy, np.zeros_like(yy), np.zeros_like(yy)])
    s = solve_bvp(f, bc, yy, z0, p=[1.0], tol=1e-10, max_nodes=200000)
    if not s.success:
        raise RuntimeError(s.message)
    return s


def power(par):
    return solve_plane(*par).p[0]


print("\n(2) solve_bvp (tol 1e-10), 20 random sets, four unequal slip lengths; central difference (relative step 1e-4)")
rng2 = np.random.default_rng(20261207)
e2 = 0.0; e3 = 0.0; ekf = 0.0
for i in range(20):
    Dl = 10 ** rng2.uniform(-1, 1); g = 10 ** rng2.uniform(-3, -0.5)
    sl = list(10 ** rng2.uniform(-2, 0.5, 4))
    par = [Dl, g] + sl
    s = solve_plane(*par); tt = s.p[0]
    w0p, w1p = s.sol(0.0)[2], s.sol(1.0)[2]
    sag = [-tt**2, -tt**2, -g * w0p**2, -g * w1p**2]
    # comparison with the closed form
    tk = float(fT(*[mp.mpf(v) for v in par]))
    ekf = max(ekf, abs(tt / tk - 1))
    rel_diffs = []
    for j in range(4):
        h = 1e-4 * sl[j]
        pp, pm_ = list(par), list(par); pp[2 + j] += h; pm_[2 + j] -= h
        d = (power(pp) - power(pm_)) / (2 * h)
        rel_diffs.append(abs(d / sag[j] - 1))
    e2 = max(e2, max(rel_diffs))
    # (3) variational: F = P
    yy = np.linspace(0, 1, 4001); z = s.sol(yy)
    up = (tt - Dl * z[1]) / (1 + Dl)
    Phi = up**2 + Dl * (up + z[1])**2 + Dl * z[1]**2 + g * z[2]**2
    F = np.trapezoid(Phi, yy) if hasattr(np, "trapezoid") else np.trapz(Phi, yy)
    F += z[0][0]**2 / sl[0] + (z[0][-1] - 1)**2 / sl[1] + g * z[1][0]**2 / sl[2] + g * z[1][-1]**2 / sl[3]
    e3 = max(e3, abs(F / tt - 1))
    if i < 5:
        print(f"   set {i + 1}: Delta={Dl:.3f}, gb={g:.2e}, l=({sl[0]:.3f}, {sl[1]:.3f}, {sl[2]:.3f}, {sl[3]:.3f}): P={tt:.8f};"
              f" relative differences {', '.join(f'{v:.1e}' for v in rel_diffs)}; F/P-1={F / tt - 1:.1e}")
print(f"   20 sets: max relative difference (central difference vs identity) = {e2:.2e} ; solve_bvp vs closed-form P: {ekf:.2e} ;"
      f" F = P (quadrature, 4001 points): {e3:.2e}")
ok2 = e2 <= 1e-6
print(f"\nCRITERION 1 (field equations reduce correctly to plane flow): {'yes' if ok0 else 'no'}")
print(f"CRITERION 2 (symbolic: < 1e-40 at 50 digits and exact algebra 0): {'yes' if (ok1 and ok1s) else 'no'}")
print(f"CRITERION 3 (numerical: relative difference <= 1e-6, 20 sets): {'yes' if ok2 else 'no'}")
print(f"CRITERION 4 (F = P, <= 1e-6): {'yes' if e3 <= 1e-6 else 'no'}")
print(f"Time: {time.time() - T0:.0f} s")
