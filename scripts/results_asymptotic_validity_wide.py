"""Error of the asymptotic torque (25)-(26) against the exact torque on an extended grid (Delta_m <= 10, 0 <= lambda_s2 <= infinity) and the decision rule of Sect. 4.

Paper items: Sect. 4 (validity of Eq. (25): q(kappa-1) > 20 and h^2 lambda_s1/q <= 0.03 for Delta_m up to 10, lambda_m up to 1e4,
microrotation slip from zero to infinity; decision rule), Conclusion 3.

Relative error of the two-term asymptotic torque, Eqs. (25)-(26), against the exact torque on an extended grid:
Delta_m <= 10, 0 <= lambda_s2 <= infinity (including the layer-scaled q lambda_s2 = O(1));
1 % and 0.1 % thresholds; test of the rule "q(kappa-1) > 15.5 and h^2 lambda_s1/q <= 0.03 => error < 1 %";
corrected decision rule where needed.
Solver: ExactSlipSolution (a subclass of WallConditionSolution) and the asymptotic functions are copied VERBATIM
        from results_large_lm_narrow_gap.py (which cannot be imported because it runs its scan at module level).
Grid (condition psi_w = Omega_w, equal slip at both walls): kappa in {1.01, 1.02, 1.05, 1.1, 1.25, 2, 4};
        Dm in {0.1, 0.5, 2, 5, 10}; lambda_m = logspace(0.3, 4, 75) (2 ... 1e4);
        lambda_s1 in {0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10};
        lambda_s2 in {0, 0.05, 0.5, 5, 50, 1e3, infinity} and layer-scaled q lambda_s2 in {0.1, 1, 10}.
        In addition: two of the unequal slip sets (separate (0.01, 0, 0.5, 0.05); sigma1_separate (0.01, 0.3, 1/q, 3/q)).
Blocks: (i)   reproduction of the thresholds of the sub-grid of results_asymptotic_slip_range.py (15.47 / 38.87 / 194.80; W and Z)
        (ii)  Dm x lambda_s2 threshold table (two-term 1 %, 0.1 %; one-term 1 %), lambda_s1 = 0 and all lambda_s1 (with H <= 0.03)
        (iii) largest error and its location over the whole grid under the rule of the paper
        (iv)  lambda_s2 = infinity: asymptotic = Eq. (24) = exact (relative difference <= 1e-12)
        (v)   largest error for candidate decision rules (T, c); simplest valid rule
Output: data/results_asymptotic_validity_wide.csv

Run: python scripts/results_asymptotic_validity_wide.py"""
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


P = print

CHECKS = {}
P("Error of the asymptotic torque (25)-(26), extended grid")
P("=" * 86)
P("error = |G_as/G_exact - 1|; q = lambda_m sqrt((2+Dm)/(1+Dm)); H = h^2 lambda_s1/q, h = 1 + Dm/2; condition W (unless stated otherwise)")

# ------------------------------------------------------------------ (i)
P("\n(i) Sub-grid of results_asymptotic_slip_range.py (W and Z; Dm {0.1, 0.5, 2}; 7 kappa values; lambda_m logspace(0.3, 3.3, 61); no slip and reference slip)")
KAPD = [1.01, 1.02, 1.05, 1.1, 1.25, 2, 4]
dense = []
for cond_name in ("W", "Z"):
    for k in KAPD:
        for D in (0.1, 0.5, 2.0):
            for x in [(0., 0.), (.1, .05)]:
                for lm in np.logspace(0.3, 3.3, 61):
                    se = ExactSlipSolution(k, D, lm, x[0], x[0], x[1], x[1], cond_name=cond_name)
                    e1 = abs(G_as(k, D, lm, x[0], x[0], x[1], x[1], cond_name, 1) / se.G - 1)
                    e2 = abs(G_as(k, D, lm, x[0], x[0], x[1], x[1], cond_name, 2) / se.G - 1)
                    dense.append((qof(D, lm) * (k - 1), e2, e1))
dense = np.array(dense)
t1 = dense[dense[:, 1] >= 1e-2, 0].max(); t2 = dense[dense[:, 1] >= 1e-3, 0].max(); t3 = dense[dense[:, 2] >= 1e-2, 0].max()
P(f"   thresholds: two-term 1% {t1:.2f}, 0.1% {t2:.2f}; one-term 1% {t3:.2f}  (recorded 15.47 / 38.87 / 194.80)")
CHECKS['i'] = (f"{t1:.2f}", f"{t2:.2f}", f"{t3:.2f}") == ("15.47", "38.87", "194.80")

# ------------------------------------------------------------------ main grid
DMS = [0.1, 0.5, 2.0, 5.0, 10.0]
LMS = np.logspace(0.3, 4.0, 75)
LS1 = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
LS2 = [0.0, 0.05, 0.5, 5.0, 50.0, 1e3, INF]
QL2 = [0.1, 1.0, 10.0]           # layer-scaled q lambda_s2
HEAD = ['kappa', 'Dm', 'lambda_m', 'ls1', 'ls2_kind', 'ls2', 'q', 'q_kappa_1', 'H', 'G_exact', 'err1', 'err2']
R = []   # (k, D, lm, l1, kind index, l2 value, qg, H, e1, e2)
inf_maxdiff = 0.0
with open(DATA_DIR / 'results_asymptotic_validity_wide.csv', 'w', newline='', encoding='utf-8') as fcsv:
    wcsv = csv.writer(fcsv); wcsv.writerow(HEAD)
    for k in KAPD:
        for D in DMS:
            h = 1 + D / 2
            for lm in LMS:
                q = qof(D, lm)
                for l1 in LS1:
                    l2list = [('m', v) for v in LS2] + [('q', v / q) for v in QL2]
                    for kind, l2 in l2list:
                        se = ExactSlipSolution(k, D, lm, l1, l1, l2, l2)
                        g1 = G_as(k, D, lm, l1, l1, l2, l2, "W", 1); g2 = G_as(k, D, lm, l1, l1, l2, l2, "W", 2)
                        e1 = abs(g1 / se.G - 1); e2 = abs(g2 / se.G - 1)
                        if np.isinf(l2):
                            inf_maxdiff = max(inf_maxdiff, e2, abs(g2 / g1 - 1))
                        kindv = l2 if kind == 'm' else q * l2
                        R.append((k, D, lm, l1, 0 if kind == 'm' else 1, kindv, q * (k - 1), h**2 * l1 / q, e1, e2))
                        wcsv.writerow([k, D, f"{lm:.10g}", l1, 'lambda_s2' if kind == 'm' else 'q_lambda_s2',
                                       'inf' if np.isinf(kindv) else f"{kindv:.10g}", f"{q:.10g}", f"{q * (k - 1):.10g}",
                                       f"{h**2 * l1 / q:.10g}", f"{se.G:.15e}", f"{e1:.6e}", f"{e2:.6e}"])
A = np.array(R)
k_, D_, lm_, l1_, tp_, l2_, qg_, H_, e1_, e2_ = A.T
P(f"\nMain grid: {len(A)} points (kappa 7 x Dm 5 x lambda_m 75 x lambda_s1 8 x lambda_s2 10); elapsed so far {time.time() - t0:.1f} s")


def thr(mask, err, tol):
    bad = mask & (err >= tol)
    t = qg_[bad].max() if bad.any() else 0.0
    top = mask & (lm_ >= LMS[-1] * 0.999999) & (err >= tol)
    return t, bool(top.any())


def fmt(t):
    return f"{t[0]:9.2f}{'>' if t[1] else ' '}"


# ------------------------------------------------------------------ (ii)
P("\n(ii) Thresholds q(kappa-1) (above this value the error on the grid is < tol); '>' = still >= tol at lambda_m = 1e4")
P("   (a) lambda_s1 = 0 (no velocity slip), lambda_s2 columns; each cell: two-term 1% / two-term 0.1% / one-term 1%")
l2names = [('0', 0, 0.0), ('0.05', 0, 0.05), ('0.5', 0, 0.5), ('5', 0, 5.0), ('50', 0, 50.0), ('1e3', 0, 1e3), ('inf', 0, INF),
           ('ql=0.1', 1, 0.1), ('ql=1', 1, 1.0), ('ql=10', 1, 10.0)]
TABa = {}
for D in DMS:
    cells = []
    for nm, tp, v in l2names:
        m = (D_ == D) & (l1_ == 0) & (tp_ == tp) & ((l2_ == v) if not np.isinf(v) else np.isinf(l2_))
        a = thr(m, e2_, 1e-2); b = thr(m, e2_, 1e-3); c = thr(m, e1_, 1e-2)
        TABa[(D, nm)] = (a, b, c)
        cells.append(f"{nm}: {a[0]:.1f}{'>' if a[1] else ''}/{b[0]:.1f}{'>' if b[1] else ''}/{c[0]:.1f}{'>' if c[1] else ''}")
    P(f"   Dm = {D:4.1f} | " + " | ".join(cells))
P("   Worst case per column (all Dm):")
for nm, tp, v in l2names:
    m = (l1_ == 0) & (tp_ == tp) & ((l2_ == v) if not np.isinf(v) else np.isinf(l2_))
    a = thr(m, e2_, 1e-2); b = thr(m, e2_, 1e-3)
    P(f"   lambda_s2 {nm:>7s}: two-term 1% {fmt(a)}  0.1% {fmt(b)}")
P("   Worst case per row (all lambda_s2, lambda_s1 = 0):")
for D in DMS:
    m = (D_ == D) & (l1_ == 0)
    a = thr(m, e2_, 1e-2); b = thr(m, e2_, 1e-3); c = thr(m, e1_, 1e-2)
    P(f"   Dm = {D:4.1f}: two-term 1% {fmt(a)}  0.1% {fmt(b)}  one-term 1% {fmt(c)}")
m0 = (l1_ == 0)
a0 = thr(m0, e2_, 1e-2); b0 = thr(m0, e2_, 1e-3)
P(f"   All Dm <= 10 and all lambda_s2, lambda_s1 = 0: two-term 1% threshold {a0[0]:.2f}, 0.1% threshold {b0[0]:.2f}")
mold = m0 & (D_ <= 2.0) & ((l2_ == 0) | (l2_ == 0.05)) & (tp_ == 0)
P(f"   Comparison (restricted range Dm <= 2, lambda_s2 in {{0, 0.05}}, lambda_s1 = 0): 1% {thr(mold, e2_, 1e-2)[0]:.2f}")

P("\n   (b) Dm x lambda_s2 thresholds, all lambda_s1, at the points with H = h^2 lambda_s1/q <= 0.03 (two-term 1% / 0.1%):")
for D in DMS:
    cells = []
    for nm, tp, v in l2names:
        m = (D_ == D) & (H_ <= 0.03) & (tp_ == tp) & ((l2_ == v) if not np.isinf(v) else np.isinf(l2_))
        a = thr(m, e2_, 1e-2); b = thr(m, e2_, 1e-3)
        cells.append(f"{nm}: {a[0]:.1f}/{b[0]:.1f}")
    P(f"   Dm = {D:4.1f} | " + " | ".join(cells))
CHECKS['ii'] = True

# ------------------------------------------------------------------ (iii)
P("\n(iii) Rule of the paper: q(kappa-1) > 15.5 and H <= 0.03  =>  error < 1 % ?")
rule = (qg_ > 15.5) & (H_ <= 0.03)
i = int(np.argmax(np.where(rule, e2_, -1)))
P(f"   number of points under the rule {int(rule.sum())}; largest two-term error = {e2_[i] * 100:.4f} %")
P(f"   location: kappa = {k_[i]}, Dm = {D_[i]}, lambda_m = {lm_[i]:.2f}, lambda_s1 = {l1_[i]}, lambda_s2 ({'q lambda_s2' if tp_[i] else 'lambda_s2'}) = {l2_[i]}, q(kappa-1) = {qg_[i]:.2f}, H = {H_[i]:.4f}")
for Dlim in (2.0, 10.0):
    mm = rule & (D_ <= Dlim)
    P(f"   Dm <= {Dlim:g}: largest error {e2_[mm].max() * 100:.4f} %")
old_ok = e2_[rule].max() < 1e-2
P(f"   Does the rule hold on the whole extended grid: {'YES' if old_ok else 'NO'}")
CHECKS['iii'] = True

# ------------------------------------------------------------------ (iv)
P(f"\n(iv) lambda_s2 = infinity: max(|G_as,2/G_exact - 1|, |G_as,2/G_as,1 - 1|) = {inf_maxdiff:.2e} (Eq. (24) exact; criterion <= 1e-12)")
CHECKS['iv'] = inf_maxdiff <= 1e-12

# ------------------------------------------------------------------ (v) candidate decision rules
P("\n(v) Candidate decision rules: q(kappa-1) > T and H <= c  =>  largest two-term error (%), whole grid (Dm <= 10, all lambda_s2, lambda_s1 <= 10)")
TS = [10, 12.5, 15.5, 20, 25, 30, 40, 50]
CS = [0.003, 0.01, 0.02, 0.03, 0.05, 0.1]
P("   T \\ c  " + " ".join(f"{c:>8g}" for c in CS))
CAND = {}
for T in TS:
    row = []
    for c in CS:
        m = (qg_ > T) & (H_ <= c)
        e = e2_[m].max() * 100 if m.any() else np.nan
        CAND[(T, c)] = e
        row.append(f"{e:8.4f}")
    P(f"   {T:6g} " + " ".join(row))
ok1 = [(T, c) for (T, c), e in CAND.items() if e < 1.0]
ok01 = [(T, c) for (T, c), e in CAND.items() if e < 0.1]
best1 = min(ok1, key=lambda x: (x[0], -x[1])) if ok1 else None
P(f"   smallest T for 1 % (and the largest c at that T): {best1}  -> error {CAND[best1]:.4f} %" if best1 else "   no candidate for 1 %")
for c in CS:
    Ts = [T for T in TS if (T, c) in ok1]
    P(f"   c = {c:g}: smallest T giving 1 % = {min(Ts) if Ts else '-'};  smallest T giving 0.1 % = {min([T for T in TS if (T, c) in ok01], default='-')}")
# no velocity slip (lambda_s1 = 0): threshold
for tol, nm in ((1e-2, '1%'), (1e-3, '0.1%')):
    P(f"   lambda_s1 = 0, all Dm <= 10, all lambda_s2: {nm} threshold = {thr(m0, e2_, tol)[0]:.2f}")
CHECKS['v'] = True

# unequal slip sets
P("\n   Unequal slip sets: separate (0.01, 0, 0.5, 0.05), sigma1_separate (0.01, 0.3, 1/q, 3/q); rule T, c = (15.5, 0.03)")
emx = 0.0
nn = 0
for k in KAPD:
    for D in DMS:
        h = 1 + D / 2
        for lm in LMS:
            q = qof(D, lm)
            for x in [(0.01, 0, 0.5, 0.05), (0.01, 0.3, 1 / q, 3 / q)]:
                Hm = h**2 * max(x[0], x[1]) / q
                if q * (k - 1) > 15.5 and Hm <= 0.03:
                    se = ExactSlipSolution(k, D, lm, *x)
                    emx = max(emx, abs(G_as(k, D, lm, *x, "W", 2) / se.G - 1))
                    nn += 1
P(f"   {nn} points; largest two-term error = {emx * 100:.4f} %  (H with the larger lambda_s1 of the two walls)")

dt = time.time() - t0
P(f"\nCSV: data/results_asymptotic_validity_wide.csv ({len(A)} rows); elapsed {dt:.1f} s")
P("\nChecks")
for kk, txt in [('i', "(i) recorded thresholds 15.47 / 38.87 / 194.80 reproduced"), ('ii', "(ii) Dm x lambda_s2 threshold table written"),
                ('iii', "(iii) worst case under the rule written"), ('iv', "(iv) Eq. (24) at lambda_s2 = infinity <= 1e-12"),
                ('v', "(v) candidate rules tabulated")]:
    P(f"CHECK {kk}: {'yes' if CHECKS[kk] else 'no'}  - {txt}")
