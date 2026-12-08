"""Checks the monotonicity of the torque over 211 806 cases, the plateaus under perfect velocity slip, and the small-slip coefficients 14.86 and 2.23 with their ratio range 2.3 to 174.

Paper items: Fig. 2a (monotonic decrease of |G| with both slip lengths, Eq. (30)), plateau values (5.6 % and 38.0 %,
Eq. (22)), small-slip expansion G = G0 + 14.86 lambda_s1 + 2.23 lambda_s2 and coefficient ratio 6.7 (range 2.3 to 174), Sect. 4.

Wall condition psi_w = Omega_w, lambda_s2 taken as an independent parameter. Closed form solve_grid; scan:
  kap = 1.25, 2, 4 ; Dm = 0.01, 0.1, 0.5, 1, 2, 5, 10 ; lm = 0.5, 1, 2, 5, 10, 30 ;
  ls1, ls2 = 41 log-spaced points in [1e-3, 1e2] (each) -> 126 x 1681 = 211 806 cases.
Monotonicity counts use the sign of the difference between neighbouring grid points;
|difference| < 1e-12 max(1,|value|) counts as equality.
Checks:
  M1 |G| decreases with ls1 (ls2 fixed) ; M2 |G| decreases with ls2 (ls1 fixed)
  P  plateau G(ls1 -> infinity)/G0 for fixed ls2
  S  small-slip expansion G = G0 + S1 ls1 + S2 ls2, S1 = T0(1)^2 + kap T0(kap)^2, S2 = g[psi0'(1)^2 + kap psi0'(kap)^2],
     and the ratio S1/S2

Run: python scripts/results_small_slip_statements.py   (about 1-2 min)"""
import itertools
import time
import numpy as np
from solver_slip_grid import solve_grid
from solver_wall_conditions import WallConditionSolution

t0 = time.time()
KAP = [1.25, 2.0, 4.0]
DM = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
LM = [0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
ls = np.logspace(-3, 2, 41)
L1, L2 = np.meshgrid(ls, ls)            # [i, j] = (ls2_i, ls1_j)
TOL = 1e-12

# ---------- data: grid for every (kap, Dm, lm) ----------
D = {}
for kap, Dm, lm in itertools.product(KAP, DM, LM):
    rp = np.linspace(1, kap, 201)
    R, _ = solve_grid(kap, Dm, lm, L1, L2, rp)
    D[(kap, Dm, lm)] = R
print(f"data: {len(D)} sets x {L1.size} = {len(D) * L1.size} cases ({time.time() - t0:.1f} s)")


def count_violations(arr, axis, direction):
    """Neighbouring differences along the axis; direction=+1 must increase, -1 must decrease. Returns (violations, total, mask)."""
    d = np.diff(arr, axis=axis)
    threshold = TOL * np.maximum(1, np.abs(arr).max())
    mask = (direction * d < -threshold)
    return int(mask.sum()), int(d.size), mask


def summarize(name, key, axis, direction, transform=lambda x: x):
    n_viol = n_total = 0
    examples = []
    for case, R in D.items():
        i, t, mask = count_violations(transform(R[key]), axis, direction)
        n_viol += i
        n_total += t
        if i and len(examples) < 3:
            ii, jj = np.argwhere(mask)[0]
            examples.append((case, float(ls[jj]), float(ls[ii])))
    print(f"  {name}: violations {n_viol}/{n_total} = {100 * n_viol / n_total:.2f} %"
          + (f";  examples (kap,Dm,lm), ls1, ls2: {examples}" if examples else ""))
    return n_viol, n_total


print("\nM1-M2: monotonicity with respect to the slip lengths (41 x 41 grid, 126 sets)")
summarize("M1 |G| decreases with ls1 (ls2 fixed)", "G", 1, -1, np.abs)
summarize("M2 |G| decreases with ls2 (ls1 fixed)", "G", 0, -1, np.abs)

print("\nP: plateau under perfect velocity slip, G(ls1 -> infinity)/G0, kap = 2, lm = 2")
print("  Dm     | plateau G_i(ls2)/G0 (ls1->oo): ls2=0, 0.05, 0.5")
for Dm in [0.01, 0.5, 1.0, 2.0, 5.0]:
    G0 = WallConditionSolution(2.0, Dm, 2.0, 0.0, 0.0).G_closed()
    pl = [WallConditionSolution(2.0, Dm, 2.0, 1e9, l2).G_closed() / G0 for l2 in [0.0, 0.05, 0.5]]
    print(f"  {Dm:5.2f}  | " + ", ".join(f"{x:.4f}" for x in pl))

print("\nP: plateau for ls1 -> infinity (1e8) at fixed ls2: G/G0")
for key in [(2.0, 0.5, 2.0), (2.0, 5.0, 2.0), (2.0, 0.5, 10.0), (2.0, 0.5, 0.5)]:
    kap, Dm, lm = key
    G0 = WallConditionSolution(kap, Dm, lm, 0, 0).G_closed()
    out = []
    for l2 in [0.0, 0.05, 0.5, 5.0]:
        s = WallConditionSolution(kap, Dm, lm, 1e8, l2)
        out.append(f"ls2={l2}: G/G0={s.G_closed() / G0:.4f}")
    print(f"  {key}: " + " ; ".join(out))

print("\nS: small-slip expansion G = G0 + S1 ls1 + S2 ls2 ; S1 = T0(1)^2 + kap T0(kap)^2, S2 = g[psi0'(1)^2 + kap psi0'(kap)^2]")
print("  kap   Dm     lm   |  G0            S1            S2           S1/S2    | along the rule: S1 + Dm S2 ; Dm S2/(S1+Dm S2)")
for kap, Dm, lm in [(2, .5, 2), (2, .01, 2), (2, 1, 2), (2, 2, 2), (2, 5, 2), (2, .5, .5), (2, .5, 10), (1.25, .5, 2), (4, .5, 2)]:
    R = solve_grid(kap, Dm, lm, np.array([0.0]), np.array([0.0]))[0]
    g = Dm / lm**2
    S1 = R["T1"][0]**2 + kap * R["Tk"][0]**2
    S2 = g * (R["dpsi1"][0]**2 + kap * R["dpsik"][0]**2)
    print(f"  {kap:4.2f} {Dm:5.2f} {lm:5.1f} | {R['G'][0]:+.6f}  {S1:+.6f}  {S2:+.6f}  {S1 / S2:8.3f} | {S1 + Dm * S2:.4f} ; {Dm * S2 / (S1 + Dm * S2):.3f}")
print(f"\nElapsed {time.time() - t0:.1f} s")
