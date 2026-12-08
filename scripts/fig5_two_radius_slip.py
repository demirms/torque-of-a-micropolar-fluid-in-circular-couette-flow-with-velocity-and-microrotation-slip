"""Two-radius (Mooney-type) slip analysis of a micropolar fluid: Newtonian recovery to 1e-12, extracted viscosity and slip length, b_lim of Eq. (32) for 64 parameter sets, and Fig. 5.

Paper items: Fig. 5, Eqs. (31)-(32), Sect. 4 (two-radius viscometry), Conclusion 4.

Viscometric "gap / radius" method (Mooney-type two-radius extraction) in a micropolar fluid: for a fixed material
(mu_v, kappa_v = Dm mu_v, l = sqrt(gamma_v/kappa_v)) and fixed dimensional slip lengths
(b1 = mu_v/beta1, b2 = gamma_v/beta2; equal at both walls) the inner radius R is varied:
    lm = R/l, ls1 = b1/R, ls2 = b2/R.
Apparent viscosity  mu_app/mu_v = G / G_N0,  G_N0 = -2 kap^2/(kap^2-1)  (Newtonian, no slip).
Newtonian + slip (Eq. (24) with Dm = 0, G_N of solver_four_slip_lengths):  mu/mu_app = 1 + c(kap) b/R,
    c(kap) = 2 kap^2 (1 + kap^-3)/(kap^2 - 1)
=> 1/mu_app is exactly linear in x = c(kap)/R. Extraction (two measurements i = 1, 2):
    1/mu_app,i = A + B x_i  ->  mu_ext = 1/A ,  b_ext = B/A ,  beta_ext = mu_ext/b_ext.
(i)  Newtonian (Dm = 0): mu and b1 must be recovered exactly.
(ii) Micropolar: geometrically similar pair (R, 2R; kap fixed) from synthetic torque data.
     Comparison values: mu_eff = mu_v (1 + Dm/2) ; Newtonian-equivalent slip length
     b_N = mu_eff/beta1 = (1 + Dm/2) b1 ; boundary-layer (microstructure) asymptotic value
     b_lim = (1 + Dm/2) b1 - Dm delta / (2 (1 + Dm) (1 + b2/delta)) , Eq. (32),
     delta = l sqrt((1 + Dm)/(2 + Dm))  (wall-layer thickness = R/q).
(iii-a) Fixed gap h, varying R (R, 2R; kap = 1 + h/R): same linear extraction, x = c(kap)/R;
        for h/R -> 0, (x1-x2)/x1 ~ 0.19 (h/R)^2 -> ill-conditioned (recorded for the record only).
(iii-b) Fixed R, gaps h and 2h (kap_i = 1 + h_i/R): Yoshimura-Prud'homme type "different gaps".
Torque consistency: G_closed vs G_r(r) (same solver) and the reference no-slip value G0 = -4.0719460618.
Input: solver_four_slip_lengths.py (FourSlipSolution; wall condition psi_w = Omega_w).
Output: data/fig5_two_radius_table.csv, figures/fig5_two_radius_slip.pdf and .png (600 dpi).

Run: python scripts/fig5_two_radius_slip.py"""
import csv
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from solver_four_slip_lengths import FourSlipSolution, G_N
from repo_paths import DATA_DIR, FIGURE_DIR


def cfac(kap):
    return 2 * kap**2 * (1 + kap**-3) / (kap**2 - 1)


def mu_app(kap, Dm, lR, b1l, b2l, return_solution=False):
    """mu_app/mu_v; lR = l/R, b1l = b1/l, b2l = b2/l (dimensionless). Dm = 0: Newtonian (lR is only a scale)."""
    lm = 1.0 / lR
    s = FourSlipSolution(kap, Dm, lm, b1l * lR, b1l * lR, b2l * lR, b2l * lR)
    m = s.G_closed() / (-2 * kap**2 / (kap**2 - 1))
    return (m, s) if return_solution else m


def extract_two_radius(x1, m1, x2, m2):
    """Line 1/mu = A + B x through two points; returns (mu_ext, b_ext) (b in the scale of x)."""
    B = (1 / m1 - 1 / m2) / (x1 - x2); A = 1 / m1 - B * x1
    return 1 / A, B / A


def delta_l(Dm):
    return np.sqrt((1 + Dm) / (2 + Dm))


def b_lim_l(Dm, b1l, b2l):
    d = delta_l(Dm)
    return (1 + Dm / 2) * b1l - Dm * d / (2 * (1 + Dm) * (1 + b2l / d))


if __name__ == "__main__":
    np.set_printoptions(linewidth=150)
    LR = [1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5]
    BL = [0.0, 0.1, 1.0, 10.0]
    KAP = [1.1, 2.0]
    DM = [0.5, 2.0]

    # ---------------------------------------------------------------- (0) torque consistency
    print("0) Torque consistency (same solver FourSlipSolution): |G_closed - G_r(r)|/|G| , r in [1, kap], whole grid")
    emax = 0.0; cmax = 0.0
    for kap, Dm, lR, b1l, b2l in itertools.product(KAP, DM, LR + [x / 2 for x in LR], BL, BL):
        m, s = mu_app(kap, Dm, lR, b1l, b2l, return_solution=True)
        r = np.linspace(1, kap, 9)
        emax = max(emax, np.max(abs(s.G_r(r) - s.G_closed())) / abs(s.G_closed())); cmax = max(cmax, s.cond)
    print(f"   largest relative difference = {emax:.2e} ; largest condition number cond(M) = {cmax:.2e}")
    G0 = FourSlipSolution(2.0, 0.5, 2.0).G_closed()
    print(f"   reference value: kap = 2, Dm = 0.5, lm = 2, no-slip G = {G0:.10f} (reference -4.0719460618, difference {G0 + 4.0719460618:+.1e})")
    m_ref = mu_app(2.0, 0.5, 0.5, 0.0, 0.0)
    print(f"   same case mu_app/mu_v (l/R = 0.5) = {m_ref:.10f} = G/G_N0, G_N0 = -8/3")

    # ---------------------------------------------------------------- (i) Newton
    print("\n(i) Newtonian (Dm = 0), geometrically similar pair (R, 2R): mu = 1, b1 = b1/l * l (l is only a length scale)")
    en = 0.0
    for kap, lR, b1l in itertools.product(KAP, LR, [0.1, 1.0, 10.0]):
        m1 = mu_app(kap, 0.0, lR, b1l, 0.0); m2 = mu_app(kap, 0.0, lR / 2, b1l, 0.0)
        # analytical check (G_N)
        ga = G_N(kap, b1l * lR, b1l * lR) / (-2 * kap**2 / (kap**2 - 1))
        mu_e, b_e = extract_two_radius(cfac(kap) * lR, m1, cfac(kap) * lR / 2, m2)   # x = c l/R -> b in units of l
        e = max(abs(mu_e - 1), abs(b_e / b1l - 1), abs(m1 - ga))
        en = max(en, e)
    print(f"   {len(KAP) * len(LR) * 3} cases: max(|mu_ext - mu|, |b_ext/b1 - 1|, |mu_app - G_N formula|) = {en:.2e}")
    print("   (iii-a) Newtonian, fixed gap h, varying radius (R, 2R; kap_i = 1 + h/R_i), x_i = c(kap_i)/R_i:")
    print("           agreement of the torque with the formula, separation of x, (x1-x2)/x1, and extraction error (round-off amplification ~ eps x1/(x1-x2))")
    en3 = 0.0; eg3 = 0.0
    for hl, b1l in itertools.product([0.1, 1.0, 10.0], [0.1, 1.0, 10.0]):
        for Rl in [2.0, 20.0, 200.0, 2000.0]:
            k1, k2 = 1 + hl / Rl, 1 + hl / (2 * Rl)
            m1 = mu_app(k1, 0.0, 1 / Rl, b1l, 0.0); m2 = mu_app(k2, 0.0, 1 / (2 * Rl), b1l, 0.0)
            a1 = G_N(k1, b1l / Rl, b1l / Rl) / (-2 * k1**2 / (k1**2 - 1))
            a2 = G_N(k2, b1l / (2 * Rl), b1l / (2 * Rl)) / (-2 * k2**2 / (k2**2 - 1))
            eg3 = max(eg3, abs(m1 - a1), abs(m2 - a2))
            x1, x2 = cfac(k1) / Rl, cfac(k2) / (2 * Rl)
            mu_e, b_e = extract_two_radius(x1, m1, x2, m2)
            e = max(abs(mu_e - 1), abs(b_e / b1l - 1)); en3 = max(en3, e)
            if b1l == 1.0:
                print(f"     h/l={hl:5.1f}, R/l={Rl:7.0f}: h/R={hl / Rl:.1e}  (x1-x2)/x1={(x1 - x2) / x1:.2e}  error={e:.1e}")
    print(f"   36 cases: max |mu_app - G_N formula| = {eg3:.1e} ; max extraction error = {en3:.1e}")
    print("   -> (x1-x2)/x1 ~ 0.19 (h/R)^2: in a narrow gap, varying R at fixed h does not separate the slip (ill-conditioned);")
    print("      the error grows as round-off/((x1-x2)/x1); it is not a method error. Suitable variant (iii-b): fixed R, varying h.")
    print("   (iii-b) Newtonian, fixed inner radius R, gaps h and 2h (kap_i = 1 + h_i/R), x_i = c(kap_i)/R:")
    en4 = 0.0
    for hR, b1R in itertools.product([1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0], [1e-4, 1e-3, 1e-2, 0.1]):
        k1, k2 = 1 + hR, 1 + 2 * hR
        m1 = mu_app(k1, 0.0, 1.0, b1R, 0.0); m2 = mu_app(k2, 0.0, 1.0, b1R, 0.0)   # l = R (only a scale)
        mu_e, b_e = extract_two_radius(cfac(k1), m1, cfac(k2), m2)
        en4 = max(en4, abs(mu_e - 1), abs(b_e / b1R - 1))
    print(f"   24 cases (h/R = 1e-3..1, b1/R = 1e-4..0.1): max(|mu_ext - 1|, |b_ext/b1 - 1|) = {en4:.2e}")

    # ---------------------------------------------------------------- (ii) micropolar
    print("\n(ii) Micropolar, geometrically similar pair (R, 2R); l/R at the small radius.")
    print("   e_mu = mu_ext/(mu_v(1+Dm/2)) - 1 ; b_ext/l ; b_lim/l (formula) ; e_b = (b_ext - b_lim)/l ;")
    print("   b_ext/b_N - 1 (b_N = (1+Dm/2) b1, b1 > 0) ; beta_ext/beta1 - 1")
    rows = []
    hdr = ["variant", "kap", "Dm", "l_over_R", "b1_over_l", "b2_over_l", "mu_app1_over_mu_v", "mu_app2_over_mu_v",
           "mu_ext_over_mu_eff_minus1", "b_ext_over_l", "b_lim_over_l", "eb_over_l", "b_ext_over_bN_minus1", "beta_ext_over_beta1_minus1",
           "b_ext_minus_bN_over_R"]
    for kap, Dm, b1l, b2l in itertools.product(KAP, DM, BL, BL):
        print(f"   kap={kap}, Dm={Dm}, b1/l={b1l}, b2/l={b2l}:  b_lim/l = {b_lim_l(Dm, b1l, b2l):+.8f}")
        for lR in LR:
            m1 = mu_app(kap, Dm, lR, b1l, b2l); m2 = mu_app(kap, Dm, lR / 2, b1l, b2l)
            mu_e, b_e = extract_two_radius(cfac(kap) * lR, m1, cfac(kap) * lR / 2, m2)
            meff = 1 + Dm / 2; bl = b_lim_l(Dm, b1l, b2l)
            ebN = b_e / (meff * b1l) - 1 if b1l > 0 else np.nan
            # beta = mu/b ; beta1 (dimensionless, in units of mu_v/l) = 1/b1l
            ebeta = (mu_e / b_e) / (1 / b1l) - 1 if b1l > 0 else np.nan
            ebR = (b_e - meff * b1l) * lR      # (b_ext - b_N)/R : error of the slip correction in the torque
            rows.append(["ii", kap, Dm, lR, b1l, b2l, m1, m2, mu_e / meff - 1, b_e, bl, b_e - bl, ebN, ebeta, ebR])
            print(f"     l/R={lR:7.3g}: mu_app={m1:.8f}  e_mu={mu_e / meff - 1:+.3e}  b_ext/l={b_e:+.6f}  e_b={b_e - bl:+.3e}"
                  f"  b_ext/b_N-1={ebN:+.3e}  beta_ext/beta1-1={ebeta:+.3e}  (b_ext-b_N)/R={ebR:+.3e}")

    # slopes (l/R = 1e-3 .. 1e-2)
    print("\n   Log-log slopes (l/R = 1e-3 -> 1e-2): s_mu = d log|e_mu| / d log(l/R), s_b = d log|e_b| / d log(l/R)")
    smu, sb = [], []
    for kap, Dm, b1l, b2l in itertools.product(KAP, DM, BL, BL):
        sel = [r for r in rows if r[0] == "ii" and r[1] == kap and r[2] == Dm and r[4] == b1l and r[5] == b2l]
        a = [r for r in sel if r[3] == 1e-3][0]; b = [r for r in sel if r[3] == 1e-2][0]
        s1 = np.log10(abs(b[8]) / abs(a[8])); s2 = np.log10(abs(b[11]) / abs(a[11]))
        smu.append(s1); sb.append(s2)
    print(f"   s_mu: min {min(smu):.3f}, max {max(smu):.3f}, mean {np.mean(smu):.3f}  ({len(smu)} sets)")
    print(f"   s_b : min {min(sb):.3f}, max {max(sb):.3f}, mean {np.mean(sb):.3f}")
    eb3 = max(abs(r[11]) for r in rows if r[0] == "ii" and r[3] == 1e-3)
    em3 = max(abs(r[8]) for r in rows if r[0] == "ii" and r[3] == 1e-3)
    print(f"   l/R = 1e-3: max|e_mu| = {em3:.2e} , max|b_ext - b_lim|/l = {eb3:.2e} (all 128 sets)")
    sR = []
    for kap, Dm, b1l, b2l in itertools.product(KAP, DM, BL, BL):
        sel = [r for r in rows if r[0] == "ii" and r[1] == kap and r[2] == Dm and r[4] == b1l and r[5] == b2l]
        a = [r for r in sel if r[3] == 1e-3][0]; b = [r for r in sel if r[3] == 1e-2][0]
        sR.append(np.log10(abs(b[14]) / abs(a[14])))
    ebR3 = max(abs(r[14]) for r in rows if r[0] == "ii" and r[3] == 1e-3)
    ebR2 = max(abs(r[14]) for r in rows if r[0] == "ii" and r[3] == 1e-2)
    print(f"   Error of the slip correction |b_ext - b_N|/R (b_N = (1+Dm/2) b1): l/R = 1e-2 -> max {ebR2:.2e} ; l/R = 1e-3 -> max {ebR3:.2e}")
    print(f"   slope d log|b_ext-b_N|/R / d log(l/R): min {min(sR):.3f}, max {max(sR):.3f}, mean {np.mean(sR):.3f}")
    em_by = {lR: max(abs(r[8]) for r in rows if r[0] == "ii" and r[3] == lR) for lR in LR}
    print("   max|e_mu| (64 sets) versus l/R: " + ", ".join(f"{k:g}: {v:.2e}" for k, v in em_by.items()))
    eb_by = {lR: max(abs(r[14]) for r in rows if r[0] == "ii" and r[3] == lR) for lR in LR}
    print("   max|b_ext-b_N|/R (64 sets) versus l/R: " + ", ".join(f"{k:g}: {v:.2e}" for k, v in eb_by.items()))

    # mixing of the size and slip effects with opposite signs (curves of panel (a))
    print("\n   mu_app/mu_v, kap = 2, Dm = 0.5 (mu_eff/mu_v = 1.25), versus R/l:")
    for b1l, b2l in [(0, 0), (0, 10), (0.1, 0), (1, 0)]:
        vals = [mu_app(2.0, 0.5, 1 / x, b1l, b2l) for x in [1, 2, 5, 10, 30, 100, 1000]]
        print(f"     b1/l={b1l:4g}, b2/l={b2l:3g}: " + "  ".join(f"R/l={x:g}: {v:.5f}" for x, v in zip([1, 2, 5, 10, 30, 100, 1000], vals)))

    # value at which Mooney's analysis masks the slip: b_ext -> 0  <=>  b1/l = Dm delta / (2 (1+Dm)(1+Dm/2)(1+b2/delta))
    print("\n   Microstructure offset -Dm delta/(2(1+Dm)(1+b2/delta)) / l and the b1/l at which b_ext = 0 (apparent slip zero):")
    for Dm in DM:
        d = delta_l(Dm)
        for b2l in BL:
            off = b_lim_l(Dm, 0.0, b2l)
            print(f"     Dm={Dm}, b2/l={b2l:5.1f}: offset/l = {off:+.6f} ; b1/l (masked) = {-off / (1 + Dm / 2):.6f}")

    # ---------------------------------------------------------------- (iii) fixed gap
    print("\n(iii-a) Micropolar, fixed gap h, R and 2R (kap_i = 1 + h/R_i): ill-conditioned (see Newtonian (iii-a)); recorded only")
    for Dm, hl, b1l, b2l in itertools.product(DM, [1.0, 10.0], [0.0, 1.0], [0.0, 1.0]):
        for Rl in [10.0, 100.0, 1000.0]:
            k1, k2 = 1 + hl / Rl, 1 + hl / (2 * Rl)
            m1 = mu_app(k1, Dm, 1 / Rl, b1l, b2l); m2 = mu_app(k2, Dm, 1 / (2 * Rl), b1l, b2l)
            x1, x2 = cfac(k1) / Rl, cfac(k2) / (2 * Rl)
            mu_e, b_e = extract_two_radius(x1, m1, x2, m2)
            meff = 1 + Dm / 2; bl = b_lim_l(Dm, b1l, b2l)
            rows.append(["iii_a", f"h/l={hl}", Dm, 1 / Rl, b1l, b2l, m1, m2, mu_e / meff - 1, b_e, bl, b_e - bl, np.nan, np.nan, np.nan])
            print(f"   Dm={Dm}, h/l={hl:4.0f}, b1/l={b1l}, b2/l={b2l}, R/l={Rl:6.0f}: (x1-x2)/x1={(x1 - x2) / x1:.1e}  mu_app1={m1:.6f}"
                  f"  e_mu={mu_e / meff - 1:+.3e}  b_ext/l={b_e:+.6f}  b_lim/l={bl:+.6f}")

    print("\n(iii-b) Micropolar, fixed R, gaps h and 2h (kap_i = 1 + h_i/R), x_i = c(kap_i)/R  [Yoshimura-Prud'homme type 'different gaps']")
    print("   e_mu = mu_ext/mu_eff - 1 ; e_b = (b_ext - b_lim)/l ; l/R = 1e-3 and 1e-2 ; h/l = 2..1000")
    sh = []
    for lR, Dm, b1l, b2l in itertools.product([1e-3, 1e-2], DM, [0.0, 0.1, 1.0], [0.0, 1.0, 10.0]):
        meff = 1 + Dm / 2; bl = b_lim_l(Dm, b1l, b2l); line = []; ee = {}
        for hl in [2.0, 10.0, 100.0, 1000.0]:
            hR = hl * lR
            if hR > 2.0:
                continue
            k1, k2 = 1 + hR, 1 + 2 * hR
            m1 = mu_app(k1, Dm, lR, b1l, b2l); m2 = mu_app(k2, Dm, lR, b1l, b2l)
            mu_e, b_e = extract_two_radius(cfac(k1) * lR, m1, cfac(k2) * lR, m2)   # x in 1/l units -> b in l units
            rows.append(["iii_b", f"h/l={hl:g}", Dm, lR, b1l, b2l, m1, m2, mu_e / meff - 1, b_e, bl, b_e - bl, np.nan, np.nan, np.nan])
            ee[hl] = (mu_e / meff - 1, b_e - bl)
            line.append(f"h/l={hl:g}: e_mu={mu_e / meff - 1:+.2e} e_b={b_e - bl:+.2e}")
        if 10.0 in ee and 100.0 in ee:
            sh.append((np.log10(abs(ee[10.0][0]) / abs(ee[100.0][0])), np.log10(abs(ee[10.0][1]) / abs(ee[100.0][1]))))
        print(f"   l/R={lR:g}, Dm={Dm}, b1/l={b1l}, b2/l={b2l} (b_lim/l={bl:+.5f}): " + " | ".join(line))
    print("   Summary (max over 18 sets): the interaction of the wall layers decays exponentially between h/l = 2 and 10; the remaining error comes from curvature (h/R, l/R)")
    for lR in [1e-3, 1e-2]:
        for hl in [2.0, 10.0, 100.0, 1000.0]:
            sel = [r for r in rows if r[0] == "iii_b" and r[3] == lR and r[1] == f"h/l={hl:g}"]
            if sel:
                print(f"     l/R={lR:g}, h/l={hl:6g} (h/R={hl * lR:g}): max|e_mu|={max(abs(r[8]) for r in sel):.2e}"
                      f"  max|e_b|={max(abs(r[11]) for r in sel):.2e}")

    with open(DATA_DIR / "fig5_two_radius_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(hdr)
        for r in rows:
            w.writerow([r[0], r[1]] + [("%.12g" % v) if isinstance(v, float) else v for v in r[2:]])
    print(f"\nCSV: data/fig5_two_radius_table.csv ({len(rows)} rows)")

    # ---------------------------------------------------------------- figure
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9,
                         "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
    W = 174 / 25.4
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, W * 0.50))
    kap, Dm = 2.0, 0.5
    Rl = np.logspace(0, 3, 160)
    for b1l, b2l, ls, lab in [(0, 0, "k-", r"$b_1/\ell=0,\ b_2/\ell=0$"), (0, 10, "k--", r"$b_1/\ell=0,\ b_2/\ell=10$"),
                              (0.1, 0, "k-.", r"$b_1/\ell=0.1,\ b_2/\ell=0$"), (1, 0, "k:", r"$b_1/\ell=1,\ b_2/\ell=0$")]:
        a1.semilogx(Rl, [mu_app(kap, Dm, 1 / x, b1l, b2l) for x in Rl], ls, lw=1.1, label=lab)
    a1.axhline(1 + Dm / 2, color="0.5", lw=0.8)
    a1.text(120, 1 + Dm / 2 + 0.035, r"$\mu_v+\kappa_v/2$", fontsize=8, color="0.3")
    a1.set_xlabel(r"$R/\ell$"); a1.set_ylabel(r"$\mu_{\rm app}/\mu_v$")
    a1.legend(frameon=False, loc="upper right"); a1.set_xlim(1, 1000)
    a1.set_title("(a)", loc="left", fontsize=9)
    mk = {(0.5, 0.0): ("o", "-"), (0.5, 10.0): ("s", "--"), (2.0, 0.0): ("^", "-."), (2.0, 10.0): ("v", ":")}
    for (Dm_, b2l), (m, ls) in mk.items():
        sel = [r for r in rows if r[0] == "ii" and r[1] == 2.0 and r[2] == Dm_ and r[4] == 1.0 and r[5] == b2l]
        x = [r[3] for r in sel]
        a2.loglog(x, [abs(r[8]) for r in sel], "k" + ls, marker=m, ms=3.5, mfc="white", lw=0.9)
        a2.loglog(x, [abs(r[11]) for r in sel], "k" + ls, marker=m, ms=3.5, mfc="black", lw=0.9)
    xr = np.array([1e-3, 1e-2])
    a2.loglog(xr, 1e-8 * (xr / 1e-3)**2, color="0.5", lw=0.8); a2.text(1.6e-3, 4e-9, "slope 2", fontsize=8, color="0.3", va="top")
    a2.loglog(xr, 2e-2 * (xr / 1e-3), color="0.5", lw=0.8); a2.text(1.2e-3, 6e-2, "slope 1", fontsize=8, color="0.3")
    a2.set_ylim(1e-9, 1e1)
    a2.set_xlabel(r"$\ell/R$"); a2.set_ylabel("extraction error")
    h = [Line2D([], [], color="k", marker="o", mfc="white", ls="none", ms=3.5, label=r"$|\mu_{\rm ext}/(\mu_v+\kappa_v/2)-1|$"),
         Line2D([], [], color="k", marker="o", mfc="black", ls="none", ms=3.5, label=r"$|b_{\rm ext}-b_{\rm lim}|/\ell$")]
    h += [Line2D([], [], color="k", ls=ls, marker=m, mfc="white", ms=3.5, lw=0.9,
                 label=rf"$\Delta_m={d_:g},\ b_2/\ell={b_:g}$") for (d_, b_), (m, ls) in mk.items()]
    a2.set_title("(b)", loc="left", fontsize=9)
    fig.legend(handles=h, frameon=False, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    # font-size check (final size = 174 mm, scale 1)
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()]
    print(f"Figure: width 174 mm, {len(sizes)} text elements, smallest {min(sizes):.1f} pt, largest {max(sizes):.1f} pt")
    fig.savefig(FIGURE_DIR / "fig5_two_radius_slip.pdf")
    fig.savefig(FIGURE_DIR / "fig5_two_radius_slip.png", dpi=600)
    print("Figure: figures/fig5_two_radius_slip.pdf + .png (600 dpi)")
