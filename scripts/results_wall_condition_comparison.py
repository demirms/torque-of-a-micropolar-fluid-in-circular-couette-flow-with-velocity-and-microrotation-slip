"""Compares the three microrotation wall conditions (zero, spin psi_w = omega/2, wall rotation): torque differences 14.5 % and 22.2 %, inner-wall velocity difference 1.35 %.

Paper items: Sect. 4 (comparison of wall conditions: 14.5 %, 22.2 %, 1.35 %).

Table of G, v(1), psi(1), psi(kap) for the conditions (a) psi_w = 0, (b) spin psi_w = n omega with n = 1/2 and 1/4,
(c) psi_w = wall angular velocity (condition of the paper); kap = 2, Dm = 0.5, lm = 2, outer cylinder at rest;
ls1 = 0, 0.05, 0.1, 0.5, 1 with ls2 = Dm ls1 and with fixed ls2 = 0.05. The Newtonian slip torque is a reference
column. Further summaries: relative torque differences between the conditions, the inner-wall velocity range, and
the torque at very large velocity slip for fixed ls2 = 0.05 (does the torque vanish under each condition?).

Run: python scripts/results_wall_condition_comparison.py   (writes data/results_wall_condition_comparison.csv)"""
from solver_wall_conditions import WallConditionSolution
from repo_paths import DATA_DIR

K, DM, LM = 2.0, 0.5, 2.0

# ---------------- table ----------------
TK = {"a": (0.0, 0.0), "b(n=1/2)": (0.0, 0.5), "b(n=1/4)": (0.0, 0.25), "c": (1.0, 0.0)}
rows = []
print(f"\nTable: kap={K}, Dm={DM}, lm={LM}, outer cylinder at rest")
print(" ls2 rule      ls1   | condition  |   G            v(1)        psi(1)       psi(kap)   | G_Newton(ls1)")
for rule in ["Dm*ls1", "0.05"]:
    for ls1 in [0.0, 0.05, 0.1, 0.5, 1.0]:
        ls2 = DM * ls1 if rule == "Dm*ls1" else 0.05
        GN = -2 * K**3 / ((K + 1) * (K * (K - 1) + 2 * ls1 * (K**2 - K + 1)))
        for ad, (chi, n) in TK.items():
            s = WallConditionSolution(K, DM, LM, ls1, ls2, chi, n)
            row = (rule, ls1, ls2, ad, s.G_closed(), s.v(1.0)[0], s.psi(1.0)[0], s.psi(K)[0], GN)
            rows.append(row)
            print(f" ls2={rule:7s} {ls1:5.2f}  | {ad:9s}  | {row[4]:+.6f}   {row[5]:+.6f}   {row[6]:+.6f}   {row[7]:+.6f} | {GN:+.6f}")
with open(DATA_DIR / "results_wall_condition_comparison.csv", "w", encoding="utf-8", newline="\n") as f:
    f.write("ls2_rule,ls1,ls2,condition,G,v1,psi1,psi_kappa,G_Newton\n")
    for r_ in rows:
        f.write(",".join(str(x) for x in r_[:4]) + "," + ",".join(f"{x:.10f}" for x in r_[4:]) + "\n")
print("written: data/results_wall_condition_comparison.csv")

# summaries of the relative differences (for the text)
print("\nSummary: torque difference relative to (c) [%]  ((G_x - G_c)/G_c)")
for rule in ["Dm*ls1", "0.05"]:
    for ls1 in [0.0, 0.1, 1.0]:
        Gc = [r_[4] for r_ in rows if r_[0] == rule and r_[1] == ls1 and r_[3] == "c"][0]
        txt = "  ".join(f"{ad}: {100 * ([r_[4] for r_ in rows if r_[0] == rule and r_[1] == ls1 and r_[3] == ad][0] - Gc) / Gc:+6.2f}"
                        for ad in ["a", "b(n=1/2)", "b(n=1/4)"])
        print(f"  ls2={rule:7s} ls1={ls1:4.2f}: {txt}")

print("\nText ratios: (G_c - G_x)/G_x [%] (excess of (c) over x) and v(1) range [%], ls2 = Dm ls1")
for ls1 in [0.0, 0.1]:
    Gs = {r_[3]: r_[4] for r_ in rows if r_[0] == "Dm*ls1" and r_[1] == ls1}
    vs = [r_[5] for r_ in rows if r_[0] == "Dm*ls1" and r_[1] == ls1 and r_[3] in ("a", "b(n=1/2)", "c")]
    print(f"  ls1={ls1:4.2f}: c/a {100 * (Gs['c'] - Gs['a']) / Gs['a']:+.2f} %, c/b(1/2) {100 * (Gs['c'] - Gs['b(n=1/2)']) / Gs['b(n=1/2)']:+.2f} %, "
          f"v(1) range (max-min)/min = {100 * (max(vs) - min(vs)) / min(vs):.2f} %")

print("\nLarge velocity slip, ls2 = 0.05 FIXED: does the torque vanish?  G(ls1) and its force/couple split at r=1")
print("  condition  ls1      G             r^2 T(1)      (Dm/lm^2) psi'(1)   psi(1)")
for ad, (chi, n) in TK.items():
    for ls1 in [10.0, 100.0, 1e4, 1e6]:
        s = WallConditionSolution(K, DM, LM, ls1, 0.05, chi, n)
        print(f"  {ad:9s} {ls1:8.0e}  {s.G_closed():+.6e}  {s.T(1.0)[0]:+.6e}  {DM / LM**2 * s.dpsi(1.0)[0]:+.6e}      {s.psi(1.0)[0]:+.6f}")
