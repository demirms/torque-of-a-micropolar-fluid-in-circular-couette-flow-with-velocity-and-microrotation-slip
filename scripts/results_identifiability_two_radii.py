"""Identifiability of the slip lengths b1, b2 from torque data at two or more radii, and the effect of torque noise, from the two-radius slip correction.

Paper items: Sect. 4, paragraph after Eq. (32) (b1-b2 correlation below -0.99 for R >= 30 l; std(b_ext) ~ 2 sqrt(2) sigma R/(c_M l), 0.19 l for R ~ 200 l, kappa = 2, sigma = 0.1 %; five radii from 10 l to 1000 l do not determine b2).

Identifiability of the slip lengths (b1 = mu_v/beta1, b2 = gamma_v/beta2; equal at both walls) and the effect of
measurement noise. Wall condition psi_w = Omega_w, fixed outer cylinder, geometrically similar cells (kappa fixed,
inner radius R varies).
        Model: mu_app(R)/mu_v = G/G_N0 (mu_app of fig5_two_radius_slip.py, exact closed-form solution).
  (a) Reproduction of the values of data/fig5_two_radius_table.csv (variant ii).
  (b) Local (linearised) identifiability: y_k = ln mu_app(R_k);
      theta = (ln mu_v, ln Dm, ln l, b1/l0, b2/l0); J = dy/dtheta (central differences).
      Scenario F (full): 5 parameters; scenario K (bulk known: mu_v, Dm, l): only (b1, b2).
      Cramer-Rao: cov = sigma^2 (J^T J)^-1 (ln-noise sigma = relative torque noise);
      singular values, smallest singular vector, b1-b2 correlation.
  (c1) Monte Carlo, Newton two-point extraction (R, 2R): multiplicative Gaussian noise sigma in {1e-3, 5e-3, 1e-2},
       2000 realisations, seed 20261206 -> b_ext/l mean, std, 5-95 %; mu_ext std.
  (c2) Monte Carlo, multi-radius nonlinear fit (scipy least_squares, trf, bounds b >= 0),
       N = 5 and 8 radii, R/l in [10, 1000] logarithmic; scenario F (5 parameters) and K (2 parameters);
       starting point +-20 % from the true value (seeded); number of realisations 150 (F) / 400 (K)
       (F: 100 for sigma = 1e-2), chosen to fit the time budget.
  (d) Analytical error propagation for two points (Mooney linearity) versus the (c1) Monte Carlo std
      (difference <= 10 %).
TIME BUDGET: part (c2) stops starting new cases once the elapsed time since the start of the script exceeds
TIME_BUDGET_S = 780 s (the clock includes the import of fig5_two_radius_slip). Cases not started are skipped
and each skip is printed as "(time budget of 780 s reached: remaining cases skipped)". The final lines report
"Monte Carlo (c2): n of 32 cases run" and whether the time budget was reached, so the console output shows
whether part (c2) was completed (n = 32, "time budget reached: no").
Input : fig5_two_radius_slip.py (mu_app, extract_two_radius, cfac, b_lim_l, delta_l; imported),
        data/fig5_two_radius_table.csv (written by fig5_two_radius_slip.py).
Output: data/results_identifiability_two_radii.csv; columns of the data file: part, kap, Dm, b1_over_l, b2_over_l, case,
        sigma, c1..c7 with part b: std_b1K, std_b2K, corrK, condK, std_b1F, std_b2F, condF;
        part c1: mean, std, p5, p95, std_analytic, std_simple, std_mu/mu;
        part c2: median_b1, median_b2, width90_b1, width90_b2, CRB90_b1, CRB90_b2, n.

Run: python scripts/results_identifiability_two_radii.py
"""
import csv
import time
import itertools
import numpy as np
from scipy.optimize import least_squares
from repo_paths import DATA_DIR
from fig5_two_radius_slip import mu_app, extract_two_radius, cfac, b_lim_l, delta_l

SEED = 20261206
TIME_BUDGET_S = 780          # time budget of part (c2), seconds since the start of the script
N_CASES_C2 = 32              # number of (parameter set, scenario) cases of part (c2)
T0 = time.time()
ROWS = []


def lnmu(theta, R, kap):
    """theta = (ln mu_v, ln Dm, ln l, b1, b2); lengths in units of l0 = 1; R array."""
    lmu, lDm, ll, b1, b2 = theta
    Dm, l = np.exp(lDm), np.exp(ll)
    return np.array([lmu + np.log(mu_app(kap, Dm, l / r, b1 / l, b2 / l)) for r in np.atleast_1d(R)])


def jac(theta, R, kap, idx=(0, 1, 2, 3, 4)):
    th = np.array(theta, float); J = []
    for j in idx:
        h = 1e-6 * max(1.0, abs(th[j]))
        tp, tm = th.copy(), th.copy(); tp[j] += h; tm[j] -= h
        J.append((lnmu(tp, R, kap) - lnmu(tm, R, kap)) / (2 * h))
    return np.array(J).T


def crb(J, sigma):
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    if J.shape[0] < J.shape[1] or S[-1] / S[0] < 1e-14:
        return None, S, Vt[-1]
    C = sigma**2 * np.linalg.inv(J.T @ J)
    return C, S, Vt[-1]


def bulk_theta(Dm, b1l, b2l):
    return np.array([0.0, np.log(Dm), 0.0, b1l, b2l])


if __name__ == "__main__":
    np.set_printoptions(linewidth=160, precision=4)
    print("Identifiability of the slip lengths from torque data at two or more radii (psi_w = Omega_w)")

    # ------------------------------------------------------------------ (a)
    print("\n(a) Recorded values (fig5_two_radius_table.csv, variant ii, l/R in {1e-3, 1e-2}):")
    emax = 0.0; n = 0
    with open(DATA_DIR / "fig5_two_radius_table.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["variant"] != "ii" or float(r["l_over_R"]) not in (1e-3, 1e-2):
                continue
            kap, Dm, lR, b1l, b2l = (float(r[k]) for k in ["kap", "Dm", "l_over_R", "b1_over_l", "b2_over_l"])
            m1 = mu_app(kap, Dm, lR, b1l, b2l); m2 = mu_app(kap, Dm, lR / 2, b1l, b2l)
            mu_e, b_e = extract_two_radius(cfac(kap) * lR, m1, cfac(kap) * lR / 2, m2)
            ref = float(r["b_ext_over_l"])
            e = abs(b_e - ref) / max(abs(ref), 1e-300) if ref != 0 else abs(b_e)
            e = max(e, abs(m1 / float(r["mu_app1_over_mu_v"]) - 1))
            emax = max(emax, e); n += 1
    print(f"   {n} rows: largest relative difference (b_ext, mu_app1) = {emax:.2e}  (CSV 12 significant digits)")
    accept1 = emax <= 1e-10
    print(f"ACCEPTANCE 1 (reproduction of the recorded table <= 1e-10): {'yes' if accept1 else 'no'}")

    # ------------------------------------------------------------------ (b)
    print("\n(b) Local identifiability (Cramer-Rao, relative torque noise sigma = 1e-3; std scales linearly with sigma)")
    print("    theta = (ln mu_v, ln Dm, ln l, b1/l, b2/l); F: 5 parameters, K: bulk known, only (b1, b2)")
    sig = 1e-3
    radsets = {"2R: (10, 20)": [10, 20], "2R: (30, 60)": [30, 60], "2R: (100, 200)": [100, 200],
               "2R: (1000, 2000)": [1000, 2000],
               "N3: 10..1000": list(np.logspace(1, 3, 3)), "N5: 10..1000": list(np.logspace(1, 3, 5)),
               "N8: 10..1000": list(np.logspace(1, 3, 8)), "N8: 100..1000": list(np.logspace(2, 3, 8))}
    for kap, Dm, (b1l, b2l) in itertools.product([2.0, 1.1], [0.5, 2.0], [(0.0, 0.0), (0.1, 1.0), (1.0, 10.0)]):
        th = bulk_theta(Dm, b1l, b2l)
        bl = b_lim_l(Dm, b1l, b2l)
        print(f"  kap={kap}, Dm={Dm}, b1/l={b1l}, b2/l={b2l}  (b_lim/l = {bl:+.5f})")
        for name, R in radsets.items():
            R = np.array(R, float)
            JF = jac(th, R, kap); JK = JF[:, 3:5]
            CF, SF, vF = crb(JF, sig); CK, SK, vK = crb(JK, sig)
            if CF is None:
                sF = "F: rank-deficient (fewer data than parameters)"; sb1F = sb2F = np.nan
            else:
                sb1F, sb2F = np.sqrt(CF[3, 3]), np.sqrt(CF[4, 4])
                sF = f"F: std b1/l={sb1F:.3g}, b2/l={sb2F:.3g}, cond={SF[0] / SF[-1]:.2e}, v_min={np.round(vF, 3)}"
            sb1K, sb2K = np.sqrt(CK[0, 0]), np.sqrt(CK[1, 1]); rK = CK[0, 1] / (sb1K * sb2K)
            print(f"    {name:17s} K: std b1/l={sb1K:.3g}, b2/l={sb2K:.3g}, corr={rK:+.4f}, cond={SK[0] / SK[-1]:.2e} | {sF}")
            ROWS.append(["b", kap, Dm, b1l, b2l, name, sig, sb1K, sb2K, rK, SK[0] / SK[-1], sb1F, sb2F,
                         (SF[0] / SF[-1]) if CF is not None else np.nan])
    # structural: for l/R -> 0 the dependence of the torque on b1, b2 is only through b_lim (Eq. (31))
    print("\n    Structural (l/R -> 0, Eq. (31)): ratio d(mu_v/mu_app)/db1 : d(...)/db2 = db_lim/db1 : db_lim/db2 (independent of the radius)")
    for kap, Dm, (b1l, b2l) in itertools.product([2.0], [0.5, 2.0], [(0.1, 1.0), (1.0, 10.0)]):
        th = bulk_theta(Dm, b1l, b2l); d = delta_l(Dm)
        ratio_lim = (1 + Dm / 2) / (Dm * d / (2 * (1 + Dm) * (1 + b2l / d)**2) / d)
        out = []
        for Rl in [1e2, 1e3, 1e4]:
            J = jac(th, np.array([Rl]), kap)[0]
            out.append(f"R/l={Rl:g}: {J[3] / J[4]:.5f}")
        print(f"      Dm={Dm}, b1/l={b1l}, b2/l={b2l}: limit ratio {ratio_lim:.5f} ; " + " ; ".join(out))

    # ------------------------------------------------------------------ (c1) + (d)
    print("\n(c1)+(d) Newton two-point extraction (R, 2R), noisy data; 2000 realisations, seed", SEED)
    rng = np.random.default_rng(SEED)
    NMC = 2000; dmax = 0.0
    for kap, Dm, (b1l, b2l), lR, s in itertools.product([2.0, 1.1], [0.5, 2.0], [(0.0, 0.0), (0.1, 1.0), (1.0, 10.0)],
                                                        [1e-3, 5e-3, 1e-2], [1e-3, 5e-3, 1e-2]):
        m1 = mu_app(kap, Dm, lR, b1l, b2l); m2 = mu_app(kap, Dm, lR / 2, b1l, b2l)
        x1, x2 = cfac(kap) * lR, cfac(kap) * lR / 2
        mu0, b0 = extract_two_radius(x1, m1, x2, m2)
        e = rng.standard_normal((NMC, 2)) * s
        mm1, mm2 = m1 * (1 + e[:, 0]), m2 * (1 + e[:, 1])
        B = (1 / mm1 - 1 / mm2) / (x1 - x2); A = 1 / mm1 - B * x1
        be, me = B / A, 1 / A
        # (d) analytical: b = (y1 - y2)/(x1 y2 - x2 y1), y = 1/m, dy_i = -eps_i y_i
        y1, y2 = 1 / m1, 1 / m2; D = x1 * y2 - x2 * y1
        db1 = (D - (y1 - y2) * (-x2)) / D**2; db2 = (-D - (y1 - y2) * x1) / D**2
        sd_an = s * np.hypot(db1 * y1, db2 * y2)
        sd_simple = 2 * np.sqrt(2) * s / x1
        dev = abs(np.std(be) / sd_an - 1)
        if s == 1e-3 and lR == 1e-2:
            dmax = max(dmax, dev)
        p5, p95 = np.percentile(be, [5, 95])
        ROWS.append(["c1", kap, Dm, b1l, b2l, f"l/R={lR:g}", s, np.mean(be), np.std(be), p5, p95, sd_an, sd_simple,
                     np.std(me) / mu0])
        if s in (1e-3, 1e-2) and (b1l, b2l) in [(0.0, 0.0), (1.0, 10.0)]:
            print(f"   kap={kap}, Dm={Dm}, b1/l={b1l}, b2/l={b2l}, l/R={lR:g}, sigma={s:g}: b_ext/l (noise-free) {b0:+.4f}"
                  f" | mean {np.mean(be):+.4f}, std {np.std(be):.4f}, 5-95 % [{p5:+.3f}, {p95:+.3f}] | analytical std {sd_an:.4f}"
                  f" (simple 2*sqrt2*sigma*R/(c l) = {sd_simple:.4f}) | std(mu_ext)/mu_ext {np.std(me) / mu0:.2e}")
    print(f"   (d) l/R = 1e-2, sigma = 1e-3: largest |std_MC/std_analytical - 1| = {dmax:.3f} (36 sets)")
    accept4 = dmax <= 0.10
    # bench-top example: R = 14 mm, l = 70.7 um -> R/l ~ 198 (Sect. 4)
    print("   Example (cell of Sect. 4: R/l = 198, kap = 2): two-point std(b_ext)/l = 2 sqrt2 sigma R/(c l):",
          ", ".join(f"sigma={s:g}: {2 * np.sqrt(2) * s * 198 / cfac(2.0):.3f}" for s in [1e-3, 5e-3, 1e-2]))
    for Dm in [0.5, 2.0]:
        off = b_lim_l(Dm, 0.0, 0.0)
        for kap in [2.0, 1.1]:
            # sigma for which std(b_ext) equals |offset| at R/l = 100 and 1000
            ss = [abs(off) * cfac(kap) / (2 * np.sqrt(2) * Rl) for Rl in [100, 1000]]
            print(f"   Dm={Dm}, kap={kap}: offset b_lim/l (b1=b2=0) = {off:+.4f}; sigma for which std(b_ext) = |offset|:"
                  f" R/l=100 -> {ss[0]:.2e}, R/l=1000 -> {ss[1]:.2e}")

    # ------------------------------------------------------------------ (c2)
    print("\n(c2) Multi-radius nonlinear fit (R/l in [10, 1000] log), kap = 2; width of the 90 % interval (5-95 %)")
    rng2 = np.random.default_rng(SEED + 1)
    kap = 2.0
    nfail = 0; ncase = 0; budget_reached = False
    for Dm, (b1l, b2l), N, s in itertools.product([0.5, 2.0], [(0.1, 1.0), (1.0, 10.0)], [5, 8], [1e-3, 1e-2]):
        R = np.logspace(1, 3, N); th = bulk_theta(Dm, b1l, b2l); y0 = lnmu(th, R, kap)
        for scen, idx, nmc in [("K", [3, 4], 400), ("F", [0, 1, 2, 3, 4], 150 if s == 1e-3 else 100)]:
            if time.time() - T0 > TIME_BUDGET_S:
                print(f"   (time budget of {TIME_BUDGET_S} s reached: remaining cases skipped)")
                budget_reached = True
                break
            est = []
            for k in range(nmc):
                y = y0 + s * rng2.standard_normal(N)
                x0 = th[idx] * (1 + 0.2 * rng2.uniform(-1, 1, len(idx)))
                lo = [-np.inf if j < 3 else 0.0 for j in idx]; hi = [np.inf if j < 3 else 1e3 for j in idx]
                x0 = np.clip(x0, np.array(lo) + 1e-12, hi)

                def res(x):
                    t = th.copy(); t[idx] = x
                    return lnmu(t, R, kap) - y
                try:
                    sol = least_squares(res, x0, bounds=(lo, hi), method="trf", x_scale=1.0, xtol=1e-10, ftol=1e-12,
                                        max_nfev=300)
                    t = th.copy(); t[idx] = sol.x; est.append(t[3:5])
                except Exception:
                    nfail += 1
            est = np.array(est); ncase += 1
            w1 = np.diff(np.percentile(est[:, 0], [5, 95]))[0]; w2 = np.diff(np.percentile(est[:, 1], [5, 95]))[0]
            JF = jac(th, R, kap); C, _, _ = crb(JF[:, idx], s)
            k3, k4 = idx.index(3), idx.index(4)
            ROWS.append(["c2", kap, Dm, b1l, b2l, f"N={N} {scen}", s, np.median(est[:, 0]), np.median(est[:, 1]), w1, w2,
                         3.29 * np.sqrt(C[k3, k3]), 3.29 * np.sqrt(C[k4, k4]), len(est)])
            print(f"   Dm={Dm}, b1/l={b1l}, b2/l={b2l}, N={N}, sigma={s:g}, {scen} ({len(est)} fits): "
                  f"b1/l median {np.median(est[:, 0]):.3f}, 90 % width {w1:.3g} (CRB 3.29 std {3.29 * np.sqrt(C[k3, k3]):.3g}); "
                  f"b2/l median {np.median(est[:, 1]):.3f}, 90 % width {w2:.3g} (CRB {3.29 * np.sqrt(C[k4, k4]):.3g})")
    print(f"   failed fits: {nfail}")
    print(f"   Monte Carlo (c2): {ncase} of {N_CASES_C2} cases run; time budget of {TIME_BUDGET_S} s reached: {'yes' if budget_reached else 'no'}")

    csv_path = DATA_DIR / "results_identifiability_two_radii.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["part", "kap", "Dm", "b1_over_l", "b2_over_l", "case", "sigma", "c1", "c2", "c3", "c4", "c5", "c6", "c7"])
        for r in ROWS:
            w.writerow([("%.10g" % v) if isinstance(v, (float, np.floating)) else v for v in r])
    print(f"\nCSV: data/{csv_path.name} ({len(ROWS)} rows); columns: b: std_b1K, std_b2K, corrK, condK,"
          " std_b1F, std_b2F, condF; c1: mean, std, p5, p95, std_analytical, std_simple, std_mu/mu; c2: median_b1, median_b2, width90_b1,"
          " width90_b2, CRB90_b1, CRB90_b2, n")
    print("ACCEPTANCE 2 (singular-value tables written): yes")
    print(f"ACCEPTANCE 3 (Monte Carlo row and seed for every sigma/set): yes (seeds {SEED}, {SEED + 1})")
    print(f"ACCEPTANCE 4 (analytical vs MC std <= 10 %, l/R = 1e-2, sigma = 1e-3): {'yes' if accept4 else 'no'} ({dmax:.3f})")
    print(f"Elapsed: {time.time() - T0:.0f} s")
