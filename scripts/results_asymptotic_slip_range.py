"""Accuracy of the asymptotic formula (25) as a function of the velocity slip length: 1 % thresholds, the condition h^2 lambda_s1/q <= 0.03 and the leading-order no-slip excess.

Paper items: Sect. 4 (accuracy of Eq. (25): q(kappa-1) > 15.5 and 195, h^2 lambda_s1/q <= 0.03 for lambda_s1 up to 10),
Sect. 3.1 (leading-order no-slip excess and plateau expansion), Conclusion 3.

Dependence of the accuracy thresholds of the two-term asymptotic torque, Eqs. (25)-(26), on the velocity slip length.
Solver: ExactSlipSolution (a subclass of WallConditionSolution) and the asymptotic functions are copied VERBATIM
        from results_large_lm_narrow_gap.py (which cannot be imported because it runs its scan at module level).
Blocks: (a) reproduction of the dense scan of results_large_lm_narrow_gap.py
        (b) lambda_s1 range with equal wall slip: 1 % / 0.1 % / one-term 1 % thresholds, scaling h^2 lambda_s1/q
        (c) perfect velocity slip (lambda_s1 = 1e3, infinity): Eqs. (25)-(26) do not apply
        (e) leading-order formulas of Sect. 3.1 against the exact narrow-gap table
            (data/results_large_lm_narrow_gap.csv written by results_large_lm_narrow_gap.py)
Output: data/results_asymptotic_slip_range.csv

Run: python scripts/results_asymptotic_slip_range.py   (needs data/results_large_lm_narrow_gap.csv)"""
import csv
import time
import numpy as np
from solver_wall_conditions import WallConditionSolution
from repo_paths import DATA_DIR

t0 = time.time()
INF = np.inf
CONDITIONS = {"W": (1.0, 0.0), "Z": (0.0, 0.0), "S": (0.0, 0.5)}


class ExactSlipSolution(WallConditionSolution):   # verbatim from results_large_lm_narrow_gap.py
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


P = print

CHECKS = {}
CSV_ROWS = []
HEAD = ['block', 'condition', 'kappa', 'Dm', 'lambda_m', 'ls1', 'ls2', 'q', 'q_kappa_1', 'h2_ls1_over_q', 'err1', 'err2']


def record(block, cond_name, k, D, lm, l1, l2):
    q = qof(D, lm); h = 1 + D / 2
    se = ExactSlipSolution(k, D, lm, l1, l1, l2, l2, cond_name=cond_name)
    g1 = G_as(k, D, lm, l1, l1, l2, l2, cond_name, 1); g2 = G_as(k, D, lm, l1, l1, l2, l2, cond_name, 2)
    r = (block, cond_name, k, D, lm, l1, l2, q, q * (k - 1), h**2 * l1 / q, abs(g1 / se.G - 1), abs(g2 / se.G - 1))
    CSV_ROWS.append(r)
    return r


P("Asymptotic torque, Eqs. (25)-(26): range of the velocity slip length and narrow-gap scalings")
P("=" * 90)
P("Note: ExactSlipSolution and the asymptotic functions are copied verbatim from results_large_lm_narrow_gap.py; error = |G_as/G_exact - 1|; q = lambda_m sqrt((2+Dm)/(1+Dm)).")

# ---------------------------------------------------------------- (a)
P("\n(a) Reproduction of the dense scan of results_large_lm_narrow_gap.py")
DMS = [0.1, 0.5, 2.0]
KAPD = [1.01, 1.02, 1.05, 1.1, 1.25, 2, 4]
LMD = np.logspace(0.3, 3.3, 61)
dense = []
for cond_name in ("W", "Z"):
    for k in KAPD:
        for D in DMS:
            for x in [(0., 0.), (.1, .05)]:       # (ls1, ls2) equal at inner/outer wall
                for lm in LMD:
                    r = record('a_dense', cond_name, k, D, float(lm), x[0], x[1])
                    dense.append((r[8], r[11], r[10]))
dense = np.array(dense)
thr_a = {}
for tol in (1e-1, 1e-2, 1e-3):
    thr_a[('2', tol)] = dense[dense[:, 1] >= tol, 0].max()
    P(f"   dense scan, two-term error >= {tol:g}: largest q(kappa-1) = {thr_a[('2', tol)]:.2f}")
for tol in (1e-1, 1e-2):
    thr_a[('1', tol)] = dense[dense[:, 2] >= tol, 0].max()
    P(f"   dense scan, one-term error >= {tol:g}: largest q(kappa-1) = {thr_a[('1', tol)]:.2f}")
P(f"   dense scan definition: W and Z; no slip and reference slip (lambda_s1,i = lambda_s1,o = 0.1, lambda_s2,i = lambda_s2,o = 0.05); Dm in {DMS}; "
  f"kappa in {KAPD}; lambda_m = logspace(0.3, 3.3, 61) (1.995 ... 1995); {len(dense)} points.")
CHECKS['a'] = abs(thr_a[('2', 1e-2)] - 15.47) <= 0.01
P(f"   values quoted in Sect. 4: 15.5 / 195; reproduced {thr_a[('2', 1e-2)]:.2f} / {thr_a[('1', 1e-2)]:.2f} (two-term 0.1 % threshold: {thr_a[('2', 1e-3)]:.2f})")

# ---------------------------------------------------------------- (b)
P("\n(b) Slip range: scan of lambda_s1 with equal wall slip")
LS1 = [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
LS2 = [0.0, 0.05]
LMB = np.logspace(0.3, 4.0, 75)
res = []      # (ls1, ls2, cond_name, k, D, lm, q_gap, H, h1, h2)
for l1 in LS1:
    for l2 in LS2:
        for cond_name in ("W", "Z"):
            for k in KAPD:
                for D in DMS:
                    for lm in LMB:
                        r = record('b_slip', cond_name, k, D, float(lm), float(l1), l2)
                        res.append((l1, l2, cond_name, k, D, float(lm), r[8], r[9], r[10], r[11]))
nres = len(res)
P(f"   {nres} points; lambda_m = logspace(0.3, 4.0, 75) = {LMB[0]:.3f} ... {LMB[-1]:.1f}; kappa in {KAPD}; Dm in {DMS}; lambda_s2 in {LS2}; conditions W, Z")
arr_l1 = np.array([r[0] for r in res]); arr_l2 = np.array([r[1] for r in res])
arr_qg = np.array([r[6] for r in res]); arr_H = np.array([r[7] for r in res])
arr_h1 = np.array([r[8] for r in res]); arr_h2 = np.array([r[9] for r in res]); arr_lm = np.array([r[5] for r in res])


def threshold(mask, err, tol):
    """Largest q(kappa-1) with error >= tol; 'not reached': whether any configuration still has error >= tol at the largest lambda_m of the grid."""
    bad = mask & (err >= tol)
    thr = arr_qg[bad].max() if bad.any() else 0.0
    top = mask & (arr_lm >= LMB[-1] * 0.999999) & (err >= tol)
    return thr, bool(top.any())


P("\n   Threshold table (worst case over all lambda_s2, conditions, Dm, kappa; lambda_m 2 ... 1e4):")
P(f"   {'ls1':>6s} | {'two-term 1%':>11s} {'two-term 0.1%':>13s} {'one-term 1%':>11s} | not (not reached on the grid: >)")
TAB = {}
for l1 in LS1:
    m = arr_l1 == l1
    t1, u1 = threshold(m, arr_h2, 1e-2); t2, u2 = threshold(m, arr_h2, 1e-3); t3, u3 = threshold(m, arr_h1, 1e-2)
    TAB[l1] = (t1, t2, t3, u1, u2, u3)
    nots = ", ".join(n for n, u in (("2t 1%", u1), ("2t 0.1%", u2), ("1t 1%", u3)) if u) or "-"
    P(f"   {l1:6g} | {t1:11.2f} {t2:13.2f} {t3:11.2f} | {nots}")
P("\n   Same, restricted to lambda_m <= 2000 (range of the control grid; same kappa and Dm):")
P(f"   {'ls1':>6s} | {'two-term 1%':>11s} {'two-term 0.1%':>13s} {'one-term 1%':>11s} | not")
TAB2 = {}
for l1 in LS1:
    m = (arr_l1 == l1) & (arr_lm <= 2000)
    t1 = arr_qg[m & (arr_h2 >= 1e-2)].max(); t2 = arr_qg[m & (arr_h2 >= 1e-3)].max(); t3 = arr_qg[m & (arr_h1 >= 1e-2)].max()
    lmmax = arr_lm[m].max()
    u = [bool((m & (arr_lm >= lmmax * 0.999999) & (e >= tol)).any()) for e, tol in ((arr_h2, 1e-2), (arr_h2, 1e-3), (arr_h1, 1e-2))]
    TAB2[l1] = (t1, t2, t3, u)
    P(f"   {l1:6g} | {t1:11.2f} {t2:13.2f} {t3:11.2f} | {'not reached: ' + str(u) if any(u) else '-'}")

P("\n   Thresholds versus lambda_s2 (lambda_s1 x lambda_s2; two-term 1% and 0.1% only; lambda_m 2 ... 1e4):")
for l1 in LS1:
    for l2 in LS2:
        m = (arr_l1 == l1) & (arr_l2 == l2)
        a, ua = threshold(m, arr_h2, 1e-2); b, ub = threshold(m, arr_h2, 1e-3)
        P(f"   lambda_s1 = {l1:5g}, lambda_s2 = {l2:4g}: 1% {a:9.2f}{' (>)' if ua else ''}   0.1% {b:9.2f}{' (>)' if ub else ''}")

P("\n   Configuration that sets the threshold (lambda_s1 = 1 and 10, 1%):")
for l1 in (1, 10):
    m = (arr_l1 == l1) & (arr_h2 >= 1e-2)
    i = np.argmax(np.where(m, arr_qg, -1))
    r = res[i]
    P(f"   lambda_s1 = {l1}: condition {r[2]}, kappa {r[3]}, Dm {r[4]}, lambda_s2 {r[1]}, lambda_m {r[5]:.1f}, q(kappa-1) = {r[6]:.2f}, h^2 lambda_s1/q = {r[7]:.3f}, err2 = {r[9] * 100:.2f} %")

# scaling: H = h^2 lambda_s1 / q
P("\n   Scaling test: largest error for h^2 lambda_s1/q <= c and q(kappa-1) > threshold (points with lambda_s1 > 0; all lambda_s2, conditions, Dm, kappa)")
P(f"   {'c':>6s} | q(kappa-1) > 15.5: {'n':>6s} {'max err2 %':>12s} | q(kappa-1) > 38.9: {'n':>6s} {'max err2 %':>12s}")
sc = {}
for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
    m1 = (arr_l1 > 0) & (arr_H <= c) & (arr_qg > 15.5)
    m2 = (arr_l1 > 0) & (arr_H <= c) & (arr_qg > 38.9)
    e1 = arr_h2[m1].max() * 100 if m1.any() else np.nan
    e2 = arr_h2[m2].max() * 100 if m2.any() else np.nan
    sc[c] = (e1, e2, int(m1.sum()), int(m2.sum()))
    P(f"   {c:6g} | {'':18s}{int(m1.sum()):6d} {e1:12.4f} | {'':18s}{int(m2.sum()):6d} {e2:12.4f}")
cmax1 = max([c for c, v in sc.items() if v[0] < 1.0], default=None)
cmax2 = max([c for c, v in sc.items() if v[1] < 0.1], default=None)
P(f"   largest c (from the list): q(kappa-1) > 15.5 and H <= c -> error < 1 %: c = {cmax1};  q(kappa-1) > 38.9 and H <= c -> error < 0.1 %: c = {cmax2}")
# relation to the combined parameter
m = (arr_l1 > 0) & (arr_qg > 15.5)
ratio = arr_h2[m] / (1 / arr_qg[m]**2 + arr_H[m]**2)
P(f"   err2 / (1/[q(kappa-1)]^2 + H^2): q(kappa-1) > 15.5, lambda_s1 > 0 ({int(m.sum())} points): min {ratio.min():.3g}, median {np.median(ratio):.3g}, max {ratio.max():.3g}")
mH = (arr_l1 > 0) & (arr_H >= 0.1) & (arr_qg > 15.5)
if mH.any():
    P(f"   H >= 0.1 and q(kappa-1) > 15.5 ({int(mH.sum())} points): err2 range {arr_h2[mH].min() * 100:.4f} ... {arr_h2[mH].max() * 100:.3f} %; err2/H^2 range {(arr_h2[mH] / arr_H[mH]**2).min():.3g} ... {(arr_h2[mH] / arr_H[mH]**2).max():.3g}")
# approximate threshold: ratio of the q(kappa-1) threshold to lambda_s1 for the largest lambda_s1
P("   Threshold/lambda_s1 (two-term 1%): " + ", ".join(f"{l1}: {TAB[l1][0] / l1:.1f}" for l1 in LS1 if l1 >= 1))
# thresholds quoted in the paper
lim_l1 = [l1 for l1 in LS1 if TAB[l1][0] <= 15.5 + 1e-9 and TAB[l1][1] <= 38.9 + 1e-9 and TAB[l1][2] <= 195 + 1e-9]
P(f"   Largest lambda_s1 that does NOT exceed the thresholds (15.5 / 38.9 / 195) (all three): {max(lim_l1) if lim_l1 else 'none'}; "
  f"for the two-term 1 % only: {max([l1 for l1 in LS1 if TAB[l1][0] <= 15.5 + 1e-9], default='none')}; "
  f"for the two-term 0.1 % only: {max([l1 for l1 in LS1 if TAB[l1][1] <= 38.9 + 1e-9], default='none')}")
CHECKS['b'] = all(np.isfinite(TAB[l1][0]) for l1 in LS1) and TAB[1][0] > 0 and TAB[10][0] > 0 and not TAB[1][3] and not TAB[10][3]

# ---------------------------------------------------------------- (c)
P("\n(c) Perfect velocity slip (lambda_s2 = 0.05, kappa = 2, Dm = 0.5)")
k, D, l2 = 2.0, 0.5, 0.05
P(f"   {'lm':>5s} {'ls1':>7s} | {'G exact':>13s} {'plateau (22) as':>15s} {'plateau exact(oo)':>17s} | {'G/plateau(22)':>13s} | {'G_Eq25':>13s} {'G25/G':>9s}  {'F/(q A0)':>10s}")
c_rows = []
for lm in (30, 100, 1000):
    pl_as = Gplato_as(k, D, lm, l2, l2)
    pl_ex = ExactSlipSolution(k, D, lm, INF, INF, l2, l2).G
    for l1 in (1e3, INF):
        s = ExactSlipSolution(k, D, lm, l1, l1, l2, l2)
        q = qof(D, lm)
        if np.isinf(l1):
            P(f"   {lm:5d} {'oo':>7s} | {s.G:13.6e} {pl_as:14.6e} {pl_ex:15.6e} | {s.G / pl_as:11.5f} | {'Eq.(25): 1/|G| -> infinity (G -> 0)':>40s}")
            c_rows.append((lm, 'inf', s.G, pl_as, pl_ex, s.G / pl_as, np.nan, np.nan))
        else:
            g25 = G_as(k, D, lm, l1, l1, l2, l2, "W")
            fr = Ff(k, D, q, l1, l1, l2, l2, "W") / q / A0f(k, D, l1, l1)
            P(f"   {lm:5d} {l1:7g} | {s.G:13.6e} {pl_as:14.6e} {pl_ex:15.6e} | {s.G / pl_as:11.5f} | {g25:13.6e} {g25 / s.G:9.4f}  {fr:10.4f}")
            c_rows.append((lm, l1, s.G, pl_as, pl_ex, s.G / pl_as, g25, g25 / s.G))
P("   (G exact: condition W, exact solver; plateau (22) as: Gplato_as; G_Eq25: two-term Eq. (25); F/(q A0): ratio of the second term to the leading term.)")
CHECKS['c'] = len(c_rows) == 6

# ---------------------------------------------------------------- (e)
P("\n(e) Leading-order formulas of Sect. 3.1 against the exact narrow-gap table")
Dm = 0.5
with open(DATA_DIR / 'results_large_lm_narrow_gap.csv', encoding='utf-8') as fh:
    tab = list(csv.DictReader(fh))


def row(k, lm, l1, l2):
    for r in tab:
        if (abs(float(r['kappa']) - k) < 1e-9 and abs(float(r['Dm']) - 0.5) < 1e-9 and abs(float(r['lambda_m']) - lm) < 1e-9
                and abs(float(r['ls1']) - l1) < 1e-12 and abs(float(r['ls2']) - l2) < 1e-12):
            return r
    raise KeyError((k, lm, l1, l2))


P("   Rows of results_large_lm_narrow_gap.csv (Dm = 0.5): exact value | leading order | exact/leading")
P(f"   {'kappa':>5s} {'lm':>5s} {'q(k-1)':>8s} | W-Z % exact  lead  ratio | W-S % exact  lead  ratio | max psi-red % exact  lead  ratio | plateau(ls2=0)/G0 % exact  lead  ratio | plateau(.05)/G0 % exact  lead(ls2=O(1))  ratio | G0/GN0 exact  lead  ratio")
T9 = [(1.02, 100), (1.02, 1000), (1.05, 100), (1.05, 1000), (1.1, 2), (1.1, 30), (1.1, 100), (1.1, 1000), (2, 2), (2, 30), (2, 100), (2, 1000)]
t9 = {}
for k, lm in T9:
    q = qof(Dm, lm); hq = Dm / ((1 + Dm) * q)
    r0 = row(k, lm, 0.0, 0.0); r5 = row(k, lm, 0.0, 0.05)
    wz = float(r0['W_Z_diff']) * 100; wz_l = hq * 100
    lead_s = Dm * (k**2 - k + 1) / ((1 + Dm) * k * (k - 1) * q) * 100
    ws = float(r0['W_S_diff']) * 100; mp = float(r0['max_psi_slip_reduction']) * 100
    pl0 = float(r0['plateau_G0']) * 100; pl0_l = Dm * (k - 1) / ((1 + Dm) * k * q) * 100
    pl5 = float(r5['plateau_G0']) * 100; pl5_l = Dm * (k**2 - 1) / (k * lm**2 * (k * 0.05 + 0.05)) * 100
    g0 = float(r0['G0_GN0']); g0_l = (1 + Dm / 2) * (1 + (Dm / (1 + Dm)) * (k**2 - k + 1) / (k * (k - 1)) / q)
    t9[(k, lm)] = dict(wz=wz, ws=ws, mp=mp, pl0=pl0, pl5=pl5, g0=g0, q=q)
    P(f"   {k:5.2f} {lm:5d} {q * (k - 1):8.2f} | {wz:9.4f} {wz_l:7.4f} {wz / wz_l:6.3f} | {ws:8.4f} {lead_s:8.4f} {ws / lead_s:6.3f} | {mp:9.4f} {lead_s:8.4f} {mp / lead_s:6.3f} | "
      f"{pl0:10.5f} {pl0_l:9.5f} {pl0 / pl0_l:6.3f} | {pl5:10.6f} {pl5_l:10.6f} {pl5 / pl5_l:6.3f} | {g0:8.4f} {g0_l:8.4f} {g0 / g0_l:6.3f}")
P("   Leading order: W-Z = Dm/[(1+Dm)q]; W-S = max psi-reduction = Dm(k^2-k+1)/[(1+Dm)k(k-1)q]; plateau(ls2=0) = Dm(k-1)/[(1+Dm)kq];")
P("   plateau(ls2) = Dm(k^2-1)/[k lm^2 (k ls2,i + ls2,o)] (ls2 = O(1), q ls2 >> 1); G0/GN0 = (1+Dm/2)[1 + Dm(k^2-k+1)/((1+Dm)k(k-1)q)]")
P("   The plateau/G0 (ls2 = 0.05) column refers to ls2 = 0.05 at both walls.")

P("\n   Plateau/G0 and G0/GN0 values at lambda_m = 100 (Dm = 0.5, no slip):")
for k in (1.02, 2.0):
    r0 = row(k, 100, 0.0, 0.0); r5 = row(k, 100, 0.0, 0.05)
    P(f"   kappa = {k}: G0/G_N0 = {float(r0['G0_GN0']):.4f}; G0 = {float(r0['G_W']):.6f}; plateau/G0 (ls2 = 0) = {float(r0['plateau_G0']) * 100:.5f} %; "
      f"plateau/G0 (ls2 = 0.05) = {float(r5['plateau_G0']) * 100:.5f} %")

# ---------------------------------------------------------------- CSV, checks
with open(DATA_DIR / 'results_asymptotic_slip_range.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh); w.writerow(HEAD)
    for r in CSV_ROWS:
        w.writerow([f"{v:.12e}" if isinstance(v, float) else v for v in r])
allfin = all(np.isfinite([r[7], r[8], r[9], r[10], r[11]]).all() for r in CSV_ROWS)
dt = time.time() - t0
CHECKS['finite'] = allfin
P(f"\nCSV: data/results_asymptotic_slip_range.csv ({len(CSV_ROWS)} rows); all values finite: {allfin}; elapsed {dt:.1f} s")
P("\nChecks")
for kk, txt in [('a', "(a) dense-scan threshold equals the recorded 15.47"), ('b', "(b) thresholds finite and reached for lambda_s1 = 1, 10"),
                ('c', "(c) Eq. (25) deviation under perfect velocity slip reported"), ('finite', "all error values finite")]:
    P(f"CHECK {kk}: {'yes' if CHECKS[kk] else 'no'}  - {txt}")
