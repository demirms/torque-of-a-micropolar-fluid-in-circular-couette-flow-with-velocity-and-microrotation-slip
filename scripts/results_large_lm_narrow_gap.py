"""Exact torque at large lambda_m and in narrow gaps versus the asymptotic formula (25): validity q(kappa-1) > 15.5 (195 for the leading term), plateau 0.017 %, slip reduction 0.39 %, wall-condition differences 2.7 % and 12.5 %.

Paper items: Sect. 4 (accuracy of Eq. (25), narrow gaps), Eq. (25), Conclusions 2 and 3.

Numerical tables from the exact closed-form solution at large lambda_m and in the narrow-gap regime (kap -> 1),
and verification of the asymptotics of Eq. (25).

Solver: rows of WallConditionSolution (scaled Bessel functions ive/kve, scaled_bessel_basis) + separate wall slip
        lengths + general (chi, n) + infinite-slip rows (T = 0 or psi' = 0).
        For chi = 1, n = 0 the same system as FourSlipSolution (comparison below).
Conditions: W  psi_w = Omega_w (chi = 1, n = 0; the main condition of the paper)
            Z  psi_w = 0       (chi = 0, n = 0)
            S  psi_w = omega/2 (chi = 0, n = 1/2)
Asymptotics (derived with SymPy, residuals 0):
   1/|G| = A0 + F/q + O(q^-2),  A0 = (k^2-1)/((2+D)k^2) + l1i + l1o/k^3
   F_W = -c [X_i^2/(1+q l2i) + X_o^2/(k^5 (1+q l2o))]
   F_Z = -c X_o/k^5 [k^2 X_i/(1+q l2i) + X_o/(1+q l2o)]
   c = 4D/((2+D)(1+D)), h = 1 + D/2, X_i = 1/2 + h l1i, X_o = k/2 - h l1o
   S (n = 1/2): 1/|G| = A0 exactly (for every q)
   L_q = (1+k)/q + (1-k^2)/(2 k q^2) + O(q^-3)  (plateau, cf. Eqs. (22)-(23))
Outputs: data/results_large_lm_asymptotic_accuracy.csv, data/results_large_lm_narrow_gap.csv

Run: python scripts/results_large_lm_narrow_gap.py"""
import csv
import time
import numpy as np
from solver_wall_conditions import WallConditionSolution
from solver_four_slip_lengths import FourSlipSolution
from repo_paths import DATA_DIR

t0 = time.time()
INF = np.inf

CONDITIONS = {"W": (1.0, 0.0), "Z": (0.0, 0.0), "S": (0.0, 0.5)}


class ExactSlipSolution(WallConditionSolution):
    """Exact solution with separate slip lengths and general (chi, n) condition; includes infinite-slip rows."""
    def __init__(self, kap, Dm, lm, l1i=0., l1o=0., l2i=0., l2o=0., cond_name="W"):
        self.l1i, self.l1o, self.l2i, self.l2o = map(float, (l1i, l1o, l2i, l2o))
        chi, n = CONDITIONS[cond_name]
        super().__init__(kap, Dm, lm, ls1=0.0, ls2=0.0, chi=chi, n=n, om2=0.0)

    def _solve(self):
        kap, n, inf = self.kap, self.n, np.isinf
        V1, Vp1, P1, Pp1, T1, W1 = [x[0] for x in self.rows(1.0)]
        Vk, Vpk, Pk, Ppk, Tk, Wk = [x[0] for x in self.rows(kap)]
        M = np.vstack([-T1 if inf(self.l1i) else V1 - self.l1i * T1,
                       Tk if inf(self.l1o) else Vk + self.l1o * Tk,
                       -Pp1 if inf(self.l2i) else P1 - n * W1 - self.l2i * Pp1,
                       Ppk if inf(self.l2o) else Pk - n * Wk + self.l2o * Ppk])
        b = np.array([0.0 if inf(self.l1i) else 1.0, 0.0, 0.0 if inf(self.l2i) else self.chi, 0.0])
        self.M, self.b = M, b
        self.cond = np.linalg.cond(M)
        self.Cs = np.linalg.solve(M, b)

    @property
    def G(self):
        return self.G_closed()


def qof(Dm, lm):
    return lm * np.sqrt((2 + Dm) / (1 + Dm))


def A0f(k, D, l1i, l1o):
    return (k**2 - 1) / ((2 + D) * k**2) + l1i + l1o / k**3


def Ff(k, D, q, l1i, l1o, l2i, l2o, cond_name):
    c = 4 * D / ((2 + D) * (1 + D)); h = 1 + D / 2
    Xi, Xo = 0.5 + h * l1i, k / 2 - h * l1o
    si, so = q * l2i, q * l2o
    if cond_name == "W":
        return -c * (Xi**2 / (1 + si) + Xo**2 / (k**5 * (1 + so)))
    if cond_name == "Z":
        return -c * Xo / k**5 * (k**2 * Xi / (1 + si) + Xo / (1 + so))
    return 0.0


def G_as(k, D, lm, l1i, l1o, l2i, l2o, cond_name, terms=2):
    q = qof(D, lm)
    inv = A0f(k, D, l1i, l1o) + (Ff(k, D, q, l1i, l1o, l2i, l2o, cond_name) / q if terms == 2 else 0.0)
    return -1.0 / inv


def Gplato_as(k, D, lm, l2i, l2o):
    q = qof(D, lm); g = D / lm**2
    Lq = (1 + k) / q + (1 - k**2) / (2 * k * q**2)
    return -g * k / (k * l2i + l2o + Lq)


def GN0(k):
    return -2 * k**2 / (k**2 - 1)


P = print


# ---------------------------------------------------------------------------
P("Large lambda_m and narrow gap: exact tables and asymptotic verification")
P("=" * 78)

# 0) Acceptance: recorded values at lambda_m = 2
P("\n0) Comparison with the recorded values (kap = 2, Dm = 0.5, lm = 2)")
s = ExactSlipSolution(2, .5, 2); ref = FourSlipSolution(2, .5, 2)
P(f"   G0 (W, no slip)   this solver = {s.G:+.12f}   FourSlipSolution = {ref.G_closed():+.12f}   recorded -4.0719460618   |difference| = {abs(s.G - ref.G_closed()):.1e}")
sp_ = ExactSlipSolution(2, .5, 2, INF, INF, .05, .05); rp = FourSlipSolution(2, .5, 2, 1e14, 1e14, .05, .05)
P(f"   plateau/G0 (ls1 = oo, ls2 = 0.05) = {sp_.G / s.G * 100:.4f} %   (recorded 5.63 %; FourSlipSolution with ls1 = 1e14: {rp.G_closed() / ref.G_closed() * 100:.4f} %)")
sr = ExactSlipSolution(2, .5, 2, .1, .1, .05, .05)
P(f"   reference (ls1 = 0.1, ls2 = 0.05): G = {sr.G:+.10f} (recorded -2.930352)")
emax = 0.0
for (k, D, lm) in [(2, .5, 2), (1.25, 5, 10), (4, 2, .5), (1.1, .5, 30)]:
    for x in [(0, 0, 0, 0), (.1, .5, .05, 1), (.01, 0, .5, .05), (1, .1, 0, .2)]:
        emax = max(emax, abs(ExactSlipSolution(k, D, lm, *x).G - FourSlipSolution(k, D, lm, *x).G_closed()) / abs(FourSlipSolution(k, D, lm, *x).G_closed()))
P(f"   this solver (chi=1, n=0) vs FourSlipSolution, 16 sets: largest relative difference = {emax:.1e}")
# no-slip sensitivity ratios (5.68, 24.6)
k = 2.0; T1, Tk = s.T(1.0)[0], s.T(k)[0]; p1, pk = s.dpsi(1.0)[0], s.dpsi(k)[0]
P(f"   inner/outer sensitivity (no slip): velocity {T1**2 / (k * Tk**2):.4f}, microrotation {p1**2 / (k * pk**2):.4f} (recorded 5.68, 24.6)")

# 1) values quoted earlier
P("\n1) Independent reproduction of the control values (Dm = 0.5, ls2 = 0.05 for the plateau)")
P(f"   {'kap':>4s} {'lm':>5s} | {'G0/G_N0':>8s} {'plateau/G0 %':>11s} {'q(kap-1)':>9s}")
for k in (1.1, 2.0):
    for lm in (2, 30, 100, 1000):
        s0 = ExactSlipSolution(k, .5, lm); spl = ExactSlipSolution(k, .5, lm, INF, INF, .05, .05)
        P(f"   {k:4.1f} {lm:5d} | {s0.G / GN0(k):8.4f} {spl.G / s0.G * 100:11.4f} {qof(.5, lm) * (k - 1):9.2f}")

# 2) S (n = 1/2): exactly Newtonian-type
P("\n2) Condition S (psi_w = omega/2): is 1/|G| = A0 exact? (separate slip lengths, lm 2..1000)")
emax = 0.0
for k in (1.02, 1.1, 2, 4):
    for D in (.1, .5, 2):
        for lm in (2, 30, 1000):
            for x in [(0, 0, 0, 0), (.1, .5, .05, 1), (.01, 0, .5, .05), (1, .1, 0, .2)]:
                ss = ExactSlipSolution(k, D, lm, *x, cond_name="S")
                emax = max(emax, abs(-1 / ss.G - A0f(k, D, x[0], x[1])) / A0f(k, D, x[0], x[1]))
P(f"   144 sets: max |1/|G_S| - A0| / A0 = {emax:.1e}")

# 3) Asymptotic vs exact
P("\n3) Asymptotic (A0 + F/q) vs exact: relative torque error |G_as/G - 1|")
LMS = [30, 50, 100, 200, 300, 500, 1000]
KAPS = [1.02, 1.05, 1.1, 1.25, 2.0]
DMS = [0.1, 0.5, 2.0]
# slip sets: fixed physical ls2 (q ls2 -> oo) and layer-scaled ls2 = sigma/q (sigma = 1; the general case of the asymptotics)
SLIPS = {"no_slip": (0, 0, 0, 0), "velocity": (.1, .1, 0, 0), "reference": (.1, .1, .05, .05), "separate": (.01, 0, .5, .05),
         "sigma1": "s1", "sigma1_separate": "s1a"}


def slip_values(x, D, lm):
    if x == "s1":
        return (.1, .1, 1 / qof(D, lm), 1 / qof(D, lm))
    if x == "s1a":
        return (.01, .3, 1 / qof(D, lm), 3 / qof(D, lm))
    return x


rows_as = []
for cond_name in ("W", "Z"):
    for k in KAPS:
        for D in DMS:
            for sn, x0 in SLIPS.items():
                for lm in LMS + [2, 10]:
                    x = slip_values(x0, D, lm)
                    se = ExactSlipSolution(k, D, lm, *x, cond_name=cond_name)
                    q = qof(D, lm)
                    g1 = G_as(k, D, lm, *x, cond_name, terms=1); g2 = G_as(k, D, lm, *x, cond_name, terms=2)
                    rows_as.append(dict(condition=cond_name, kappa=k, Dm=D, lambda_m=lm, slip=sn, ls1i=x[0], ls1o=x[1], ls2i=x[2], ls2o=x[3],
                                        q=q, q_gap=q * (k - 1), G_exact=se.G, G_as1=g1, G_as2=g2,
                                        err1=abs(g1 / se.G - 1), err2=abs(g2 / se.G - 1), cond=se.cond))
with open(DATA_DIR / 'results_large_lm_asymptotic_accuracy.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_as[0].keys())); w.writeheader()
    for r in rows_as:
        w.writerow({kk: (f"{v:.12e}" if isinstance(v, float) else v) for kk, v in r.items()})


def log_slope(cond_name, k, D, sn, lo=30, hi=1000):
    rr = [r for r in rows_as if r['condition'] == cond_name and r['kappa'] == k and r['Dm'] == D and r['slip'] == sn and lo <= r['lambda_m'] <= hi]
    rr.sort(key=lambda r: r['lambda_m'])
    x = np.log([r['lambda_m'] for r in rr]); y = np.log([r['err2'] for r in rr])
    return np.polyfit(x, y, 1)[0], rr


P(f"   {'cond.':5s} {'kap':>5s} {'Dm':>4s} {'slip':9s} | {'slope(30-1000)':>13s} | err2 lm=30   lm=100   lm=1000 | q(kap-1) lm=30")
for cond_name in ("W", "Z"):
    for k in KAPS:
        for D in DMS:
            for sn in SLIPS:
                e, rr = log_slope(cond_name, k, D, sn)
                hh = {r['lambda_m']: r['err2'] for r in rr}
                P(f"   {cond_name:5s} {k:5.2f} {D:4.1f} {sn:9s} | {e:13.3f} | {hh[30]:10.2e} {hh[100]:8.2e} {hh[1000]:8.2e} | {rr[0]['q_gap']:8.2f}")

# slope: cases where the layers are separate (q(kap-1) >= 10 over the whole range)
P("\n   Slope summary (lm 30-1000, only points with q(kap-1) >= 10):")
slopes = []
for cond_name in ("W", "Z"):
    for k in KAPS:
        for D in DMS:
            for sn in SLIPS:
                rr = [r for r in rows_as if r['condition'] == cond_name and r['kappa'] == k and r['Dm'] == D and r['slip'] == sn
                      and 30 <= r['lambda_m'] <= 1000 and r['q_gap'] >= 10]
                if len(rr) >= 3:
                    rr.sort(key=lambda r: r['lambda_m'])
                    e = np.polyfit(np.log([r['lambda_m'] for r in rr]), np.log([r['err2'] for r in rr]), 1)[0]
                    slopes.append((e, cond_name, k, D, sn, len(rr)))
for grp, names in [("general case (ls2 = 0 or ls2 = sigma/q, sigma fixed)", ("no_slip", "velocity", "sigma1", "sigma1_separate")),
                   ("fixed physical ls2 > 0 (q ls2 -> oo)", ("reference", "separate"))]:
    sl = np.array([x[0] for x in slopes if x[4] in names])
    P(f"   {grp}: {len(sl)} curves; slope min {sl.min():.3f}, max {sl.max():.3f}, mean {sl.mean():.3f}; with |slope+2| <= 0.2: {np.sum(abs(sl + 2) <= 0.2)}/{len(sl)}")
    for x in slopes:
        if x[4] in names and names[0] == "no_slip" and abs(x[0] + 2) > 0.2:
            P(f"     outlier: slope {x[0]:.3f}  condition {x[1]}, kap {x[2]}, Dm {x[3]}, slip {x[4]}, points {x[5]}")
P("   (for fixed ls2 > 0 the F/q term is suppressed by 1/(1 + q ls2); the remaining error is O(q^-2/(q ls2)) -> slope ~ -3 to -4: the asymptotics converge faster)")
# cases with psi'(kap) ~ 0 (deviation of the sensitivity ratio)
for (k, D, lm) in [(1.02, .5, 10), (1.1, .5, 10)]:
    s_ = ExactSlipSolution(k, D, lm)
    P(f"   check kap={k}, Dm={D}, lm={lm} (no slip): psi'(1) = {s_.dpsi(1.0)[0]:+.6e}, psi'(kap) = {s_.dpsi(k)[0]:+.6e}")
r30 = [r for r in rows_as if r['kappa'] == 2.0 and r['lambda_m'] == 30]
P(f"   kap = 2, lm = 30: largest two-term error {max(r['err2'] for r in r30) * 100:.4f} % (all Dm, slips, W/Z); largest one-term (A0) error {max(r['err1'] for r in r30) * 100:.3f} %")

# validity limit: in terms of q(kap-1)
P("\n   Validity limit: smallest q(kap-1) needed for a two-term error < 1 % / < 0.1 % (all conditions/Dm/slips)")
qg = np.array([r['q_gap'] for r in rows_as]); h2 = np.array([r['err2'] for r in rows_as])
for tol in (1e-2, 1e-3):
    bad = qg[h2 >= tol]
    P(f"     error >= {tol:g}: largest q(kap-1) = {bad.max() if bad.size else 0:.2f}  ->  for q(kap-1) > {bad.max() if bad.size else 0:.1f} the error is < {tol:g} (on this grid)")
# dense scan: no-slip W, Dm = 0.5, kap = 1.02..2
P("   Dense scan (W and Z, no slip and reference slip, Dm in {0.1, 0.5, 2}, kap in {1.01, 1.02, 1.05, 1.1, 1.25, 2, 4}, lm in logspace(0.3, 3.3, 61)):")
dense = []
for cond_name in ("W", "Z"):
    for k in (1.01, 1.02, 1.05, 1.1, 1.25, 2, 4):
        for D in DMS:
            for x in [(0, 0, 0, 0), (.1, .1, .05, .05)]:
                for lm in np.logspace(0.3, 3.3, 61):
                    se = ExactSlipSolution(k, D, lm, *x, cond_name=cond_name)
                    dense.append((qof(D, lm) * (k - 1), abs(G_as(k, D, lm, *x, cond_name) / se.G - 1), abs(G_as(k, D, lm, *x, cond_name, 1) / se.G - 1)))
dense = np.array(dense)
for tol in (1e-1, 1e-2, 1e-3):
    bad = dense[dense[:, 1] >= tol, 0]
    P(f"     two-term error >= {tol:g}: largest q(kap-1) = {bad.max():.2f}")
for tol in (1e-1, 1e-2):
    bad = dense[dense[:, 2] >= tol, 0]
    P(f"     one-term (A0) error >= {tol:g}: largest q(kap-1) = {bad.max():.2f}")

# 4) Scalings (kap = 2 and 1.1, Dm = 0.5)
P("\n4) Scalings: exact vs leading-order asymptotic (Dm = 0.5)")
P(f"   {'kap':>4s} {'lm':>5s} | {'mu_app/mu_v exact':>15s} {'as':>8s} | {'W/Z-1 % exact':>11s} {'as':>7s} | {'W/S-1 % exact':>11s} {'as':>7s} | {'max psi-slip red. % exact':>24s} {'as':>7s} | {'plateau/G0 % (l2=0) exact':>21s} {'as':>9s} | {'plateau/G0 % (l2=.05) exact':>23s} {'as':>9s}")
for k in (2.0, 1.1):
    for lm in (2, 10, 30, 100, 300, 1000):
        D = .5; q = qof(D, lm)
        sW, sZ, sS = ExactSlipSolution(k, D, lm), ExactSlipSolution(k, D, lm, cond_name="Z"), ExactSlipSolution(k, D, lm, cond_name="S")
        sInf = ExactSlipSolution(k, D, lm, 0, 0, INF, INF)
        p0, p5 = ExactSlipSolution(k, D, lm, INF, INF, 0, 0), ExactSlipSolution(k, D, lm, INF, INF, .05, .05)
        A0 = A0f(k, D, 0, 0); FW = Ff(k, D, q, 0, 0, 0, 0, "W"); FZ = Ff(k, D, q, 0, 0, 0, 0, "Z")
        mu_as = ((k**2 - 1) / (2 * k**2)) / (A0 + FW / q)
        wz_as = (FZ - FW) / q / A0 * 100
        ws_as = -FW / q / A0 * 100
        mx_as = -FW / q / A0 * 100            # G_ii/G0 = (A0 + F/q)/A0
        Gas0 = G_as(k, D, lm, 0, 0, 0, 0, "W")
        pl0_as = Gplato_as(k, D, lm, 0, 0) / Gas0 * 100; pl5_as = Gplato_as(k, D, lm, .05, .05) / Gas0 * 100
        P(f"   {k:4.1f} {lm:5d} | {sW.G / GN0(k):15.6f} {mu_as:8.5f} | {(sW.G / sZ.G - 1) * 100:11.4f} {wz_as:7.3f} | {(sW.G / sS.G - 1) * 100:11.4f} {ws_as:7.3f} | "
          f"{(1 - sInf.G / sW.G) * 100:24.4f} {mx_as:7.3f} | {p0.G / sW.G * 100:21.5f} {pl0_as:9.5f} | {p5.G / sW.G * 100:23.6f} {pl5_as:9.6f}")
P("   Leading-order formulas (no slip, W): mu_app/mu_v ~ (1+Dm/2)[1 + (Dm/(1+Dm)) (k^2-k+1)/(k(k-1)) /q];")
P("     W/Z - 1 ~ (Dm/(1+Dm))/q;  W/S - 1 ~ max psi-slip reduction ~ (Dm/(1+Dm)) (k^2-k+1)/(k(k-1)) /q;")
P("     plateau/G0 ~ Dm (k-1)/((1+Dm) k q)  (ls2 = 0),  ~ Dm (k^2-1)/(k lm^2 (k ls2i + ls2o))  (ls2 = O(1), q ls2 >> 1)")

# 5) Narrow-gap / practical-regime table
P("\n5) Practical-range table (exact solution): data/results_large_lm_narrow_gap.csv")
LM5 = [2, 10, 30, 100, 300, 1000]
L1 = [0.0, 0.01, 0.1]; L2 = [0.0, 0.05, 0.5]
rows_d = []
condmax = (0, None)
for k in KAPS:
    for D in DMS:
        for lm in LM5:
            s0 = ExactSlipSolution(k, D, lm)
            for l1 in L1:
                for l2 in L2:
                    sW = ExactSlipSolution(k, D, lm, l1, l1, l2, l2)
                    sZ = ExactSlipSolution(k, D, lm, l1, l1, l2, l2, cond_name="Z"); sS = ExactSlipSolution(k, D, lm, l1, l1, l2, l2, cond_name="S")
                    spl = ExactSlipSolution(k, D, lm, INF, INF, l2, l2)
                    sInf = ExactSlipSolution(k, D, lm, l1, l1, INF, INF); s20 = ExactSlipSolution(k, D, lm, l1, l1, 0, 0)
                    T1, Tk = sW.T(1.0)[0], sW.T(k)[0]; p1, pk = sW.dpsi(1.0)[0], sW.dpsi(k)[0]
                    Rv = Rp = np.nan
                    if l1 > 0:
                        b = ExactSlipSolution(k, D, lm, 0, 0, l2, l2).G
                        Rv = (b - ExactSlipSolution(k, D, lm, l1, 0, l2, l2).G) / (b - ExactSlipSolution(k, D, lm, 0, l1, l2, l2).G)
                    if l2 > 0:
                        b = s20.G
                        Rp = (b - ExactSlipSolution(k, D, lm, l1, l1, l2, 0).G) / (b - ExactSlipSolution(k, D, lm, l1, l1, 0, l2).G)
                    for ss in (sW, sZ, sS, spl, sInf):
                        if ss.cond > condmax[0]:
                            condmax = (ss.cond, (k, D, lm, l1, l2))
                    rows_d.append(dict(kappa=k, Dm=D, lambda_m=lm, lambda_gap=lm * (k - 1), q_gap=qof(D, lm) * (k - 1), ls1=l1, ls2=l2,
                                       G0_GN0=s0.G / GN0(k), G_W=sW.G, mu_app=sW.G / GN0(k),
                                       plateau_G0=spl.G / s0.G, plateau_Gref=spl.G / sW.G,
                                       sens_vel_inner_outer=T1**2 / (k * Tk**2), sens_psi_inner_outer=(p1**2 / (k * pk**2)) if abs(pk) > 0 else np.nan,
                                       red_vel_inner_outer=Rv, red_psi_inner_outer=Rp,
                                       max_psi_slip_reduction=1 - sInf.G / s20.G,
                                       W_Z_diff=sW.G / sZ.G - 1, W_S_diff=sW.G / sS.G - 1, cond_W=sW.cond))
with open(DATA_DIR / 'results_large_lm_narrow_gap.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_d[0].keys())); w.writeheader()
    for r in rows_d:
        w.writerow({kk: (f"{v:.10e}" if isinstance(v, float) else v) for kk, v in r.items()})
P(f"   {len(rows_d)} rows; all values finite: {all(np.isfinite([r[c] for r in rows_d for c in ('G_W', 'plateau_G0', 'W_Z_diff', 'W_S_diff', 'max_psi_slip_reduction')]))}")
P(f"   largest cond(M) = {condmax[0]:.3e} (kap, Dm, lm, ls1, ls2) = {condmax[1]}")
sx = ExactSlipSolution(1.02, 0.5, 1000); sx2 = ExactSlipSolution(1.02, 2.0, 1000, .1, .1, .5, .5)
P(f"   lm = 1000, kap = 1.02 (Dm = 0.5, no slip): G = {sx.G:+.10e}, cond(M) = {sx.cond:.3e}, finite: {np.isfinite(sx.G)}; G_r(1), G_r(1.01), G_r(1.02) = {np.array2string(sx.G_r([1, 1.01, 1.02]), precision=10)}")
P(f"   lm = 1000, kap = 1.02 (Dm = 2, ls1 = 0.1, ls2 = 0.5): G = {sx2.G:+.10e}, cond(M) = {sx2.cond:.3e}")

P("\n   Summary sub-table (Dm = 0.5, ls1 = ls2 = 0 and reference ls1 = 0.1, ls2 = 0.05):")
P(f"   {'kap':>5s} {'lm':>5s} {'lm(k-1)':>8s} {'q(k-1)':>7s} | {'G0/GN0':>7s} | {'plateau/G0 %':>10s} (ls2=0.05) | {'W/Z-1 %':>8s} {'W/S-1 %':>8s} | {'max psi red. %':>13s} | {'mu_app ref':>10s} | {'sens vel i/o':>11s} {'sens psi i/o':>10s}")
for k in KAPS:
    for lm in LM5:
        r0 = [r for r in rows_d if r['kappa'] == k and r['Dm'] == .5 and r['lambda_m'] == lm and r['ls1'] == 0 and r['ls2'] == 0][0]
        r5 = [r for r in rows_d if r['kappa'] == k and r['Dm'] == .5 and r['lambda_m'] == lm and r['ls1'] == 0 and r['ls2'] == 0.05][0]
        rr = [r for r in rows_d if r['kappa'] == k and r['Dm'] == .5 and r['lambda_m'] == lm and r['ls1'] == 0.1 and r['ls2'] == 0.05][0]
        P(f"   {k:5.2f} {lm:5d} {r0['lambda_gap']:8.2f} {r0['q_gap']:7.2f} | {r0['G0_GN0']:7.4f} | {r5['plateau_G0'] * 100:10.5f}            | {r0['W_Z_diff'] * 100:8.4f} {r0['W_S_diff'] * 100:8.4f} | {r0['max_psi_slip_reduction'] * 100:13.4f} | {rr['mu_app']:10.5f} | {r0['sens_vel_inner_outer']:11.4f} {r0['sens_psi_inner_outer']:10.4f}")
P("   Finite-slip reduction ratios at the reference slip (inner-only / outer-only), Dm = 0.5, ls1 = 0.1, ls2 = 0.05:")
for k in KAPS:
    s_ = "   kap = %.2f: " % k
    for lm in LM5:
        rr = [r for r in rows_d if r['kappa'] == k and r['Dm'] == .5 and r['lambda_m'] == lm and r['ls1'] == 0.1 and r['ls2'] == 0.05][0]
        s_ += f"lm={lm}: velocity {rr['red_vel_inner_outer']:.3f}, psi {rr['red_psi_inner_outer']:.3f};  "
    P(s_)


P(f"\nElapsed: {time.time() - t0:.1f} s")
