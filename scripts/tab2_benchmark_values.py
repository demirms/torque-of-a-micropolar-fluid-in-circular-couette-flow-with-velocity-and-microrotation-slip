"""Benchmark values of Table 2 (cases K1-K3) in 40-digit arithmetic (mpmath), compared with the double-precision closed form and a collocation solution.

Paper items: Table 2, Sect. 3.3 (benchmark values, differences 3.4e-15 and 1.8e-12).

Benchmark table for three cases with different wall slip lengths, outer cylinder at rest, wall condition
psi_w = Omega_w (Eq. (15)); Delta_m = Dm is the vortex-viscosity ratio.
          K1: kap = 2,    Dm = 0.5, lm = 2,  (ls1i, ls1o, ls2i, ls2o) = (0.1, 0.5, 0.05, 1)
          K2: kap = 1.25, Dm = 2,   lm = 5,  (0.01, 0, 0.5, 0.05)
          K3: kap = 4,    Dm = 5,   lm = 10, (1, 0.1, 0, 0.2)
Quantities: v, psi, T (Eq. (14)) at r = 1, (1+kap)/2, kap and G = -(2+Dm) C4 (Eq. (21)).
Three independent evaluations:
  (i)   mpmath, 40 significant digits: the linear system of Eq. (19) (unscaled I_n, K_n; mp.lu_solve);
        the torque is also evaluated with Eq. (20) at three radii (invariance check);
  (ii)  double precision: FourSlipSolution (scaled Bessel basis, numpy.linalg.solve);
  (iii) scipy.integrate.solve_bvp (tol 1e-10, bc_tol 1e-12, initial mesh of 11 nodes), Eqs. (13) and (15)
        written in terms of the fields (row vectors are not used).
Acceptance: |double - mp| / |mp| <= 1e-12 ; |bvp - mp| (relative) <= 1e-9. In cells where the mp value
is exactly zero (e.g. v(kap) = 0 or psi(1) = 1 from the boundary condition) the absolute difference is reported.

Run: python scripts/tab2_benchmark_values.py   (writes data/tab2_benchmark_values.csv)"""
import time
import numpy as np
import mpmath as mp
from scipy.integrate import solve_bvp
from solver_four_slip_lengths import FourSlipSolution
from check_numerical_limits_and_sensitivities import f_ode
from repo_paths import DATA_DIR

t0 = time.time()
DPS = 40
mp.mp.dps = DPS + 10          # internal computation 50 digits, report 40 digits

CASES = {
    "K1": dict(kap="2", Dm="0.5", lm="2", ls=("0.1", "0.5", "0.05", "1")),
    "K2": dict(kap="1.25", Dm="2", lm="5", ls=("0.01", "0", "0.5", "0.05")),
    "K3": dict(kap="4", Dm="5", lm="10", ls=("1", "0.1", "0", "0.2")),
}


def solve_mpmath(kap, Dm, lm, ls):
    kap, Dm, lm = mp.mpf(kap), mp.mpf(Dm), mp.mpf(lm)
    l1i, l1o, l2i, l2o = [mp.mpf(x) for x in ls]
    a = Dm / (1 + Dm); q = lm * mp.sqrt((2 + Dm) / (1 + Dm)); c0 = (1 + Dm) / (2 + Dm); g = Dm / lm**2

    def rows(r):
        r = mp.mpf(r); x = q * r
        I0, I1, K0, K1 = mp.besseli(0, x), mp.besseli(1, x), mp.besselk(0, x), mp.besselk(1, x)
        V = [c0 * r, a / q * I1, -a / q * K1, 1 / r]
        Vp = [c0, a * (I0 - I1 / x), a * (K0 + K1 / x), -1 / r**2]
        P = [c0, I0, K0, mp.mpf(0)]
        Pp = [mp.mpf(0), q * I1, -q * K1, mp.mpf(0)]
        T = [(1 + Dm) * Vp[i] - V[i] / r - Dm * P[i] for i in range(4)]
        return V, Vp, P, Pp, T

    V1, _, P1, Pp1, T1 = rows(1)
    Vk, _, Pk, Ppk, Tk = rows(kap)
    M = mp.matrix([[V1[i] - l1i * T1[i] for i in range(4)],
                   [Vk[i] + l1o * Tk[i] for i in range(4)],
                   [P1[i] - l2i * Pp1[i] for i in range(4)],
                   [Pk[i] + l2o * Ppk[i] for i in range(4)]])
    C = mp.lu_solve(M, mp.matrix([1, 0, 1, 0]))
    dot = lambda row: sum(row[i] * C[i] for i in range(4))
    out = {}
    for tag, r in (("1", mp.mpf(1)), ("m", (1 + kap) / 2), ("k", kap)):
        V, Vp, P, Pp, T = rows(r)
        out[f"v({tag})"] = dot(V); out[f"psi({tag})"] = dot(P); out[f"T({tag})"] = dot(T)
        out[f"G_r({tag})"] = r**2 * dot(T) + g * r * dot(Pp)
    out["G"] = -(2 + Dm) * C[3]
    return out, (1 + kap) / 2


def solve_double(kap, Dm, lm, ls):
    kap, Dm, lm = float(kap), float(Dm), float(lm)
    s = FourSlipSolution(kap, Dm, lm, *[float(x) for x in ls])
    out = {}
    for tag, r in (("1", 1.0), ("m", 0.5 * (1 + kap)), ("k", kap)):
        out[f"v({tag})"] = s.v(r)[0]; out[f"psi({tag})"] = s.psi(r)[0]; out[f"T({tag})"] = s.T(r)[0]
    out["G"] = float(s.G_closed())
    return out, s.cond


def solve_collocation(kap, Dm, lm, ls, tol=1e-10):
    kap, Dm, lm = float(kap), float(Dm), float(lm)
    l1i, l1o, l2i, l2o = [float(x) for x in ls]
    T = lambda y, r: (1 + Dm) * y[1] - y[0] / r - Dm * y[2]
    bc = lambda ya, yb: np.array([ya[0] - 1 - l1i * T(ya, 1.0), yb[0] + l1o * T(yb, kap),
                                  ya[2] - 1 - l2i * ya[3], yb[2] + l2o * yb[3]])
    r0 = np.linspace(1, kap, 11)
    y0 = np.vstack([(kap - r0) / (kap - 1), -np.ones_like(r0) / (kap - 1), 0.5 + 0 * r0, 0 * r0])
    s = solve_bvp(f_ode(Dm, lm), bc, r0, y0, tol=tol, bc_tol=tol * 1e-2, max_nodes=300000)
    assert s.status == 0, s.message
    g = Dm / lm**2
    out = {}
    for tag, r in (("1", 1.0), ("m", 0.5 * (1 + kap)), ("k", kap)):
        y = s.sol(r)
        out[f"v({tag})"] = y[0]; out[f"psi({tag})"] = y[2]; out[f"T({tag})"] = T(y, r)
        out[f"G_r({tag})"] = r**2 * T(y, r) + g * r * y[3]
    out["G"] = out["G_r(1)"]
    return out, s.x.size


KEYS = ["v(1)", "v(m)", "v(k)", "psi(1)", "psi(m)", "psi(k)", "T(1)", "T(m)", "T(k)", "G"]
table_rows = []
emax_d = emax_b = 0.0
print(f"Benchmark table: mpmath {DPS} significant digits (internal {mp.mp.dps}), double precision, solve_bvp tol 1e-10")
for ad, d in CASES.items():
    M, rm = solve_mpmath(d["kap"], d["Dm"], d["lm"], d["ls"])
    D, cond = solve_double(d["kap"], d["Dm"], d["lm"], d["ls"])
    B, nn = solve_collocation(d["kap"], d["Dm"], d["lm"], d["ls"])
    print(f"\n{ad}: kap = {d['kap']}, Dm = {d['Dm']}, lm = {d['lm']}, (ls1i, ls1o, ls2i, ls2o) = ({', '.join(d['ls'])});"
          f" r_m = (1+kap)/2 = {mp.nstr(rm, 6)}; cond(M) double = {cond:.2e}; bvp nodes = {nn}")
    inv = max(abs(M[f"G_r({t})"] - M["G"]) for t in ("1", "m", "k")) / abs(M["G"])
    invb = max(abs(B[f"G_r({t})"] - float(M["G"])) for t in ("1", "m", "k")) / abs(float(M["G"]))
    print(f"   torque invariance: mp max_r |G_r - G|/|G| = {mp.nstr(inv, 3)}; bvp max_r |G_r - G_mp|/|G| = {invb:.1e}")
    print(f"   {'quantity':8s} {'mpmath (40 digits)':>46s}  {'10 sig. dig.':>17s}  {'double-mp':>9s}  {'bvp-mp':>9s}  type")
    for k in KEYS:
        m = M[k]; mf = float(m)
        if abs(m) < mp.mpf(10)**(-30):
            dd, db, diff_type = abs(D[k] - mf), abs(B[k] - mf), "absolute"
        else:
            dd, db, diff_type = float(abs(mp.mpf(D[k]) - m) / abs(m)), float(abs(mp.mpf(B[k]) - m) / abs(m)), "relative"
            emax_d, emax_b = max(emax_d, dd), max(emax_b, db)
        print(f"   {k:8s} {mp.nstr(m, DPS, strip_zeros=False):>46s}  {mp.nstr(m, 10, strip_zeros=False):>17s}  {dd:9.1e}  {db:9.1e}  {diff_type}")
        table_rows.append([ad, d["kap"], d["Dm"], d["lm"], *d["ls"], k, mp.nstr(m, 10, strip_zeros=False), mp.nstr(m, 16, strip_zeros=False), f"{dd:.2e}", f"{db:.2e}", diff_type])
print(f"\nLargest relative difference (non-zero cells): double - mp = {emax_d:.1e} (criterion 1e-12: {'met' if emax_d <= 1e-12 else 'NOT MET'}); "
      f"bvp - mp = {emax_b:.1e} (criterion 1e-9: {'met' if emax_b <= 1e-9 else 'NOT MET'})")
csv = DATA_DIR / "tab2_benchmark_values.csv"
with open(csv, "w", encoding="utf-8", newline="\n") as fh:
    fh.write("case,kappa,Dm,lm,ls1i,ls1o,ls2i,ls2o,quantity,value_10sig,value_16sig,reldiff_double_mp,reldiff_bvp_mp,diff_type\n")
    for r_ in table_rows:
        fh.write(",".join(str(x) for x in r_) + "\n")
print(f"CSV: data/{csv.name} ({len(table_rows)} rows); r_m = (1+kap)/2; T = t_rtheta/(mu_v Omega), G = Gamma/(2 pi L mu_v Omega R^2)")
print(f"Elapsed {time.time() - t0:.1f} s")
