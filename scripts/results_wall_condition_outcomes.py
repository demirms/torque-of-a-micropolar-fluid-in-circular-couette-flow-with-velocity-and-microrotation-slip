"""Dependence of the results (plateau, apparent slip length, monotonicity) on the microrotation wall condition.

Paper items: Sect. 4 (wall-condition paragraph: plateau absent under zero wall microrotation and the spin condition, reduction factor 1/(kappa^2-kappa+1) of the apparent slip length, torque +0.474 for co-rotating cylinders, monotonicity), Sect. 3.2, Conclusions 1, 2 and 4.

Dependence of the results of the paper (torque plateau under perfect velocity slip, apparent slip length in the
two-radius extraction, monotonicity of the torque with the slip lengths) on the microrotation wall condition:
  W  psi_w = Omega_w (chi = 1, n = 0; condition of the paper)
  Z  psi_w = 0       (chi = 0, n = 0)
  S  psi_w = omega/2 (chi = 0, n = 1/2)
Solver: ExactSlipSolution is copied VERBATIM from results_large_lm_narrow_gap.py (which cannot be imported because it
        runs its scan at module level); WallConditionSolution is imported (also for the torque of co-rotating cylinders).
Blocks:
  (a) plateau G_inf,1/G0 for the three conditions (kap = 2, Dm = 0.5, ls2 in {0, 0.05, 0.5}, lm in {0.5, 2, 10, 100});
      also the decay of G to 0 under Z and S for large finite ls1 (1e2, 1e4, 1e6)
  (b) two-radius extraction (geometrically similar pair R, 2R; kap fixed; equal dimensional slip b1, b2 at both
      walls) for W, Z, S; l/R in {1e-3, 1e-2}; b1/l in {0, 0.1, 1}; b2/l in {0, 1, 10};
      Dm in {0.5, 2}; kap in {1.1, 2}; b_lim^W (Eq. (32)), b_lim^Z, b_lim^S = (1+Dm/2) b1 and differences
  (c) numerical confirmation of the closed forms of b_lim: |b_ext - b_lim|/l <= 1e-2 at l/R = 1e-3 (all conditions)
  (d) monotonicity: scan grid (kap {1.25, 2, 4}, Dm {0.01, 0.1, 0.5, 2, 10}, lm {0.5, 2, 10},
      ls1, ls2 = logspace(-3, 2, 9), equal at both walls) - the four wall derivatives
      lambda d ln|G| / d lambda (central difference, relative step 1e-6) for every set; fraction of the sets in
      which |G| grows with a slip length (derivative > 1e-7); also the derivatives for equal slip at both walls
  (e) values quoted in Sect. 4: no-slip W/Z - 1 = 14.5 %, W/S - 1 = 22.2 % (kap 2, Dm 0.5, lm 2);
      torque of co-rotating cylinders under Z (om2 = 1, reference slip) = +0.474
Output: data/results_wall_condition_outcomes.csv

Run: python scripts/results_wall_condition_outcomes.py"""
import csv
import time
import itertools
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


def GN0(k):
    return -2 * k**2 / (k**2 - 1)


def cfac(k):
    return 2 * k**2 * (1 + k**-3) / (k**2 - 1)


def delta_l(D):
    return np.sqrt((1 + D) / (2 + D))


def b_lim(cond_name, k, D, b1l, b2l):
    d = delta_l(D)
    base = (1 + D / 2) * b1l
    off = D * d / (2 * (1 + D) * (1 + b2l / d))
    if cond_name == "W":
        return base - off
    if cond_name == "Z":
        return base - off * (k + 1) / (k**3 + 1)
    return base


P = print

CHECKS = {}
CSV = []
HEAD = ['block', 'condition', 'kappa', 'Dm', 'lambda_m', 'ls1', 'ls2', 'value1', 'value2', 'value3']

P("Dependence of the results on the microrotation wall condition")
P("=" * 84)

# ------------------------------------------------------------------ (e) quoted values first
P("\n(e) Values quoted in Sect. 4 (kappa = 2, Dm = 0.5, lambda_m = 2)")
G0 = {c: ExactSlipSolution(2, .5, 2, cond_name=c).G for c in "WZS"}
r_wz = (G0["W"] / G0["Z"] - 1) * 100; r_ws = (G0["W"] / G0["S"] - 1) * 100
P(f"   no-slip G: W {G0['W']:.10f}, Z {G0['Z']:.10f}, S {G0['S']:.10f}")
P(f"   W/Z - 1 = {r_wz:.4f} % (quoted 14.5 %);  W/S - 1 = {r_ws:.4f} % (quoted 22.2 %)")
cr = WallConditionSolution(kap=2.0, Dm=0.5, lm=2.0, ls1=0.1, ls2=0.05, chi=0.0, n=0.0, om2=1.0).G_closed()
crW = WallConditionSolution(kap=2.0, Dm=0.5, lm=2.0, ls1=0.1, ls2=0.05, chi=1.0, n=0.0, om2=1.0).G_closed()
P(f"   torque of co-rotating cylinders (om2 = 1, lambda_s1 = 0.1, lambda_s2 = 0.05): Z {cr:+.6f} (quoted +0.474), W {crW:+.2e}")
CHECKS['e'] = round(r_wz, 1) == 14.5 and round(r_ws, 1) == 22.2 and round(cr, 3) == 0.474 and abs(crW) < 1e-12

# ------------------------------------------------------------------ (a) plateau
P("\n(a) Perfect velocity slip (lambda_s1,i = lambda_s1,o = infinity): G_inf,1/G0 (%) for the three conditions; kappa = 2, Dm = 0.5")
P(f"   {'lm':>5s} {'ls2':>5s} | {'W':>12s} {'Z':>12s} {'S':>12s} | G0 (W, same ls2)")
plateau = {}
for lm in (0.5, 2, 10, 100):
    for l2 in (0.0, 0.05, 0.5):
        row = []
        for c in "WZS":
            g0 = ExactSlipSolution(2, .5, lm, 0, 0, l2, l2, cond_name=c).G
            gi = ExactSlipSolution(2, .5, lm, INF, INF, l2, l2, cond_name=c).G
            row.append(gi / g0 * 100)
            plateau[(c, lm, l2)] = gi / g0
            CSV.append(('a_plateau', c, 2.0, 0.5, lm, 'inf', l2, gi, g0, gi / g0))
        P(f"   {lm:5g} {l2:5g} | {row[0]:12.6f} {row[1]:12.3e} {row[2]:12.3e} | {ExactSlipSolution(2, .5, lm, 0, 0, l2, l2).G:.6f}")
P("   Plateau/G0 as defined in the paper: G0 = no-slip torque under the same condition (lambda_s1 = lambda_s2 = 0).")
P("   Note: the 5.6 % and 0.017 % of the paper use the no-slip torque with lambda_s2 = 0 as the denominator; reproduction below:")
pW2 = ExactSlipSolution(2, .5, 2, INF, INF, .05, .05).G / ExactSlipSolution(2, .5, 2).G * 100
pW100 = ExactSlipSolution(2, .5, 100, INF, INF, .05, .05).G / ExactSlipSolution(2, .5, 100).G * 100
pW05 = ExactSlipSolution(2, .5, .5, INF, INF, .05, .05).G / ExactSlipSolution(2, .5, .5).G * 100
P(f"   W: lambda_m = 2, lambda_s2 = 0.05: {pW2:.4f} % (quoted 5.6 %);  lambda_m = 100: {pW100:.5f} % (quoted 0.017 %);  lambda_m = 0.5: {pW05:.3f} % (quoted 38.0 %)")
P("   Z and S, large finite lambda_s1 (equal at both walls; lambda_s2 = 0.05; lambda_m = 2): G/G0")
for c in "ZS":
    g0 = ExactSlipSolution(2, .5, 2, cond_name=c).G
    vals = []
    for l1 in (1e2, 1e4, 1e6):
        g = ExactSlipSolution(2, .5, 2, l1, l1, .05, .05, cond_name=c).G
        vals.append(g / g0)
        CSV.append(('a_large_ls1', c, 2.0, 0.5, 2.0, l1, 0.05, g, g0, g / g0))
    P(f"   {c}: lambda_s1 = 1e2: {vals[0]:.4e}, 1e4: {vals[1]:.4e}, 1e6: {vals[2]:.4e}  (lambda_s1 x G/G0 at 1e6: {vals[2] * 1e6:.4f})")
ZSmax = max(abs(plateau[(c, lm, l2)]) for c in "ZS" for lm in (0.5, 2, 10, 100) for l2 in (0.0, 0.05, 0.5))
P(f"   largest |G_inf,1/G0| (Z, S; 12 sets) = {ZSmax:.2e}")
CHECKS['a'] = round(pW2, 1) == 5.6 and round(pW100, 3) == 0.017 and ZSmax < 1e-12

# ------------------------------------------------------------------ (b), (c) two-radius extraction
P("\n(b) Two-radius extraction (R and 2R, kappa fixed; equal dimensional b1, b2 at both walls): b_ext/l and b_ext - b_lim")


def mu_app(cond_name, k, D, lR, b1l, b2l):
    lm = 1.0 / lR
    s = ExactSlipSolution(k, D, lm, b1l * lR, b1l * lR, b2l * lR, b2l * lR, cond_name=cond_name)
    return s.G / GN0(k)


def extract_two_radius(x1, m1, x2, m2):
    B = (1 / m1 - 1 / m2) / (x1 - x2); A = 1 / m1 - B * x1
    return 1 / A, B / A


P(f"   {'cond.':>5s} {'kappa':>5s} {'Dm':>4s} {'b1/l':>5s} {'b2/l':>5s} | {'l/R':>6s} | {'mu_ext/(mu_v+kappa_v/2)-1':>25s} {'b_ext/l':>11s} {'b_lim/l':>11s} {'(b_ext-b_lim)/l':>16s} | {'b_N/l':>8s}")
diff_c = {c: 0.0 for c in "WZS"}
examples = {}
for c, k, D, b1l, b2l in itertools.product("WZS", (1.1, 2.0), (0.5, 2.0), (0.0, 0.1, 1.0), (0.0, 1.0, 10.0)):
    for lR in (1e-3, 1e-2):
        m1 = mu_app(c, k, D, lR, b1l, b2l); m2 = mu_app(c, k, D, lR / 2, b1l, b2l)
        mu_e, b_e = extract_two_radius(cfac(k) * lR, m1, cfac(k) * lR / 2, m2)      # b in units of l
        bl = b_lim(c, k, D, b1l, b2l)
        emu = mu_e / (1 + D / 2) - 1
        CSV.append(('b_two_radius', c, k, D, 1 / lR, b1l, b2l, b_e, bl, emu))
        if lR == 1e-3:
            diff_c[c] = max(diff_c[c], abs(b_e - bl))
        examples[(c, k, D, b1l, b2l, lR)] = (emu, b_e, bl)
        if (k == 2.0 and b2l in (0.0, 10.0) and b1l in (0.0, 1.0)) or (k == 1.1 and b1l == 0.0 and b2l == 0.0):
            P(f"   {c:>5s} {k:5.1f} {D:4.1f} {b1l:5.1f} {b2l:5.1f} | {lR:6.0e} | {emu:25.3e} {b_e:11.6f} {bl:11.6f} {b_e - bl:16.3e} | {(1 + D / 2) * b1l:8.4f}")
P("\n(c) Largest |b_ext - b_lim|/l at l/R = 1e-3 (72 sets/condition: kappa {1.1, 2}, Dm {0.5, 2}, b1/l {0, 0.1, 1}, b2/l {0, 1, 10}):")
for c in "WZS":
    P(f"   {c}: {diff_c[c]:.3e}")
CHECKS['b'] = True
CHECKS['c'] = all(v <= 1e-2 for v in diff_c.values())
P("   Apparent slip (b1 = 0, b2 = 0) by condition, l/R = 1e-3:")
for k in (1.1, 2.0):
    for D in (0.5, 2.0):
        P("   kappa = {:.1f}, Dm = {:.1f}: ".format(k, D) + ", ".join(
            f"{c} b_ext = {examples[(c, k, D, 0.0, 0.0, 1e-3)][1]:+.4f} l" for c in "WZS"))

# ------------------------------------------------------------------ (d) monotonicity
P("\n(d) Monotonicity: sets in which |G| grows with a wall slip length (scan grid)")
KAPd = (1.25, 2.0, 4.0); DMd = (0.01, 0.1, 0.5, 2.0, 10.0); LMd = (0.5, 2.0, 10.0)
LSd = np.logspace(-3, 2, 9)
hst = 1e-6; tol = 1e-7
stats = {c: dict(n=0, any4=0, w=[0, 0, 0, 0], eq=[0, 0], maxpos=0.0, arg=None) for c in "WZS"}
for c in "WZS":
    for k, D, lm, l1, l2 in itertools.product(KAPd, DMd, LMd, LSd, LSd):
        base = [l1, l1, l2, l2]
        dl = []
        for j in range(4):
            xp = list(base); xm = list(base)
            xp[j] *= (1 + hst); xm[j] *= (1 - hst)
            gp = abs(ExactSlipSolution(k, D, lm, *xp, cond_name=c).G); gm = abs(ExactSlipSolution(k, D, lm, *xm, cond_name=c).G)
            dl.append((np.log(gp) - np.log(gm)) / (np.log(1 + hst) - np.log(1 - hst)))   # lambda d ln|G| / d lambda
        eqd = []
        for pair in ((0, 1), (2, 3)):
            xp = list(base); xm = list(base)
            for j in pair:
                xp[j] *= (1 + hst); xm[j] *= (1 - hst)
            gp = abs(ExactSlipSolution(k, D, lm, *xp, cond_name=c).G); gm = abs(ExactSlipSolution(k, D, lm, *xm, cond_name=c).G)
            eqd.append((np.log(gp) - np.log(gm)) / (np.log(1 + hst) - np.log(1 - hst)))
        s = stats[c]; s['n'] += 1
        pos = [d > tol for d in dl]
        if any(pos):
            s['any4'] += 1
        for j in range(4):
            s['w'][j] += pos[j]
        for j in range(2):
            s['eq'][j] += eqd[j] > tol
        m = max(dl)
        if m > s['maxpos']:
            s['maxpos'] = m; s['arg'] = (k, D, lm, float(l1), float(l2), int(np.argmax(dl)))
        CSV.append(('d_monotonicity', c, k, D, lm, float(l1), float(l2), max(dl), eqd[0], eqd[1]))
names = ['lambda_s1,i', 'lambda_s1,o', 'lambda_s2,i', 'lambda_s2,o']
for c in "WZS":
    s = stats[c]
    P(f"   {c}: {s['n']} sets; any wall derivative > 0: {s['any4']} ({s['any4'] / s['n'] * 100:.2f} %); "
      f"per wall: " + ", ".join(f"{names[j]} {s['w'][j]}" for j in range(4))
      + f"; for equal slip at both walls: lambda_s1 {s['eq'][0]}, lambda_s2 {s['eq'][1]} ({s['eq'][1] / s['n'] * 100:.2f} %)")
    if s['arg'] is not None:
        a = s['arg']
        P(f"      largest positive lambda d ln|G|/d lambda = {s['maxpos']:.4e} at kappa = {a[0]}, Dm = {a[1]}, lambda_m = {a[2]}, lambda_s1 = {a[3]:.3g}, lambda_s2 = {a[4]:.3g}, derivative {names[a[5]]}")
P("   (derivative = lambda d ln|G|/d lambda, central difference, relative step 1e-6; 'growth' threshold 1e-7)")
CHECKS['d'] = stats['W']['any4'] == 0

# ------------------------------------------------------------------ CSV, checks
with open(DATA_DIR / 'results_wall_condition_outcomes.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh); w.writerow(HEAD)
    for r in CSV:
        w.writerow([f"{v:.12e}" if isinstance(v, (float, np.floating)) else v for v in r])
dt = time.time() - t0
P(f"\nCSV: data/results_wall_condition_outcomes.csv ({len(CSV)} rows); elapsed {dt:.1f} s")
P("\nChecks")
for kk, txt in [('a', "(a) W plateau as quoted (5.6 %, 0.017 %); plateau 0 under Z and S"),
                ('b', "(b) two-radius table written for the three conditions"),
                ('c', "(c) |b_ext - b_lim|/l <= 1e-2 at l/R = 1e-3 (W, Z, S)"),
                ('d', "(d) fraction of positive derivatives is 0 under W; Z and S fractions reported"),
                ('e', "(e) 14.5 %, 22.2 %, +0.474 reproduced")]:
    P(f"CHECK {kk}: {'yes' if CHECKS[kk] else 'no'}  - {txt}")
