"""Fig. 4: torque -G with slip at the inner wall only, the outer wall only and both walls.

Paper items: Fig. 4a-b, Sect. 4 (inner-wall dominance, small-slip ratios 5.7 and 25, perfect-slip limits
0.084 and 0.112), Conclusion 5, Eq. (30).

kappa = 2, Delta_m = 0.5, lambda_m = 2. Panel (a): versus lambda_s1 with lambda_s2,i = lambda_s2,o = 0.05;
panel (b): versus lambda_s2 with lambda_s1,i = lambda_s1,o = 0.1. Short lines right of 10^2 are the limits
for infinite slip length. Curve data go to data/fig4_*.csv.

Run: python scripts/fig4_one_wall_slip.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from figure_style import INF, FS_LEG, W2, MM, panel_letter, save_figure, pdf_check
from repo_paths import DATA_DIR
from solver_four_slip_lengths import FourSlipSolution, G_i, G_ii

K, DM, LM = 2.0, 0.5, 2.0
S2, S1 = 0.05, 0.1


def G(*x):
    return FourSlipSolution(K, DM, LM, *x).G_closed()


G0 = G(0, 0, 0, 0)
x = np.logspace(-3, 2, 201)
a_in = np.array([G(l, 0, S2, S2) for l in x]); a_out = np.array([G(0, l, S2, S2) for l in x])
a_both = np.array([G(l, l, S2, S2) for l in x])
b_in = np.array([G(S1, S1, l, 0) for l in x]); b_out = np.array([G(S1, S1, 0, l) for l in x])
b_both = np.array([G(S1, S1, l, l) for l in x])
fa = np.column_stack([x, a_in, a_out, a_both]); fb = np.column_stack([x, b_in, b_out, b_both])
np.savetxt(DATA_DIR / "fig4a_torque_vs_ls1.csv", fa, delimiter=",", comments="",
           header="ls1,G_inner_only,G_outer_only,G_both (ls2i=ls2o=0.05; kap=2 Dm=0.5 lm=2)")
np.savetxt(DATA_DIR / "fig4b_torque_vs_ls2.csv", fb, delimiter=",", comments="",
           header="ls2,G_inner_only,G_outer_only,G_both (ls1i=ls1o=0.1; kap=2 Dm=0.5 lm=2)")

pa = [G(INF, 0, S2, S2), G(0, INF, S2, S2), G(INF, INF, S2, S2)]
pb = [G(S1, S1, INF, 0), G(S1, S1, 0, INF), G(S1, S1, INF, INF)]
print(f"G0 (no slip) = {G0:+.6f}")
print(f"Fig. 4 limits (a) {[round(float(-p), 5) for p in pa]}, G_i(0.05,0.05) = {-G_i(K, DM, LM, S2, S2):.5f}; "
      f"(b) {[round(float(-p), 5) for p in pb]}, G_ii(0.1,0.1) = {-G_ii(K, DM, S1, S1):.5f}")

rows = []
Gr = G(0, 0, S2, S2)
print("\n(a) velocity slip, lambda_s2 = 0.05 at both walls. Gref = G(0,0,0.05,0.05) =", f"{Gr:+.6f}")
print("  ls1      G_inner     G_outer     G_both      | G/G0: inner outer both | N (additivity)")
for l in [0.01, 0.1, 1.0, 10.0, INF]:
    gi, go, gb = G(l, 0, S2, S2), G(0, l, S2, S2), G(l, l, S2, S2)
    N = (1 / abs(gb) - 1 / abs(Gr)) / ((1 / abs(gi) - 1 / abs(Gr)) + (1 / abs(go) - 1 / abs(Gr)))
    ll = "inf" if l >= INF else f"{l:g}"
    print(f"  {ll:6s} {gi:+.6f} {go:+.6f} {gb:+.6f} | {gi / G0:.4f} {go / G0:.4f} {gb / G0:.4f} | {N:.4f}")
    rows.append(["a_velocity_slip", ll, gi, go, gb, gi / G0, go / G0, gb / G0, N])
Gr = G(S1, S1, 0, 0)
print("\n(b) microrotation slip, lambda_s1 = 0.1 at both walls. Gref = G(0.1,0.1,0,0) =", f"{Gr:+.6f}")
for l in [0.01, 0.1, 1.0, 10.0, INF]:
    gi, go, gb = G(S1, S1, l, 0), G(S1, S1, 0, l), G(S1, S1, l, l)
    N = (1 / abs(gb) - 1 / abs(Gr)) / ((1 / abs(gi) - 1 / abs(Gr)) + (1 / abs(go) - 1 / abs(Gr)))
    ll = "inf" if l >= INF else f"{l:g}"
    print(f"  {ll:6s} {gi:+.6f} {go:+.6f} {gb:+.6f} | {gi / G0:.4f} {go / G0:.4f} {gb / G0:.4f} | {N:.4f}")
    rows.append(["b_microrotation_slip", ll, gi, go, gb, gi / G0, go / G0, gb / G0, N])
with open(DATA_DIR / "fig4_table_one_wall_slip.csv", "w", encoding="utf-8", newline="\n") as f:
    f.write("case,ls,G_inner_only,G_outer_only,G_both,ratio_inner,ratio_outer,ratio_both,additivity_N\n")
    for r in rows:
        f.write(",".join([r[0], r[1]] + [f"{v:.8g}" for v in r[2:]]) + "\n")
print("written: data/fig4_table_one_wall_slip.csv")

print("\nSmall-slip sensitivities (from the no-slip solution) and inner/outer ratios; kappa^3 = Newtonian ratio")
for (kap, Dm, lm) in [(2, .5, 2), (2, 5, 2), (2, .5, .5), (2, .5, 10), (1.25, .5, 2), (4, .5, 2)]:
    F = FourSlipSolution(kap, Dm, lm).sensitivities()
    print(f"  kap={kap}, Dm={Dm}, lm={lm}: S1i={F[0]:.5f}, S1o={F[1]:.5f}, S1i/S1o={F[0] / F[1]:.3f} (kap^3={kap**3:g}); "
          f"S2i={F[2]:.5f}, S2o={F[3]:.5f}, S2i/S2o={F[2] / F[3]:.3f}")
print("\nNo-slip reference set, wall values: T(1), T(kap), kap^2 T(kap)/T(1); psi'(1), psi'(kap)")
s = FourSlipSolution(K, DM, LM)
print(f"  T(1)={s.T(1.0)[0]:+.6f}, T(kap)={s.T(K)[0]:+.6f}, kap^2 T(kap)/T(1) = {K**2 * s.T(K)[0] / s.T(1.0)[0]:.4f}; "
      f"psi'(1)={s.dpsi(1.0)[0]:+.6f}, psi'(kap)={s.dpsi(K)[0]:+.6f}; omega/2 (1, kap) = {s.om(1.0)[0] / 2:+.6f}, {s.om(K)[0] / 2:+.6f}")
print("Limit formulas (a): ls1 -> inf at both walls: G_i(0.05,0.05) =", f"{G_i(K, DM, LM, S2, S2):+.6f}")
print("                (b): ls2 -> inf at both walls: G_ii(0.1,0.1) =", f"{G_ii(K, DM, S1, S1):+.6f}")

STY4 = [dict(ls="--", marker="o"), dict(ls=":", marker="s", lw=1.3), dict(ls="-", marker=None)]
LAB4 = ["inner wall only", "outer wall only", "both walls"]
fig, axs = plt.subplots(1, 2, figsize=(W2, 66 * MM), layout="constrained")
for ax, ys, pl_, xl in [(axs[0], fa[:, 1:].T, pa, r"$\lambda_{s1}$"), (axs[1], fb[:, 1:].T, pb, r"$\lambda_{s2}$")]:
    for i, y in enumerate(ys):
        st = STY4[i]
        ax.plot(x, -y, color="k", ls=st["ls"], lw=st.get("lw", 1.0), marker=st["marker"],
                markevery=(0.05 + 0.04 * i, 0.12), mfc="white", mew=0.7, label=LAB4[i])
        ax.plot([1.6e2, 3.6e2], [-pl_[i]] * 2, color="k", lw=0.8)
    ax.axhline(-G0, color="0.45", lw=0.6, ls="-", zorder=0)
    ax.set_xscale("log"); ax.set_xlim(1e-3, 4.2e2); ax.set_xlabel(xl); ax.set_ylabel(r"$-\bar G$")
    ax.axvline(1e2, color="0.5", lw=0.5, ls=":")
axs[0].set_yscale("log"); axs[0].set_ylim(0.18, 5.5)
axs[0].set_yticks([0.2, 0.5, 1, 2, 4]); axs[0].set_yticklabels(["0.2", "0.5", "1", "2", "4"])
axs[0].yaxis.set_minor_formatter(mticker.NullFormatter())
axs[0].text(2e-3, -G0 * 1.07, "no slip", fontsize=FS_LEG, va="bottom", color="0.3")
axs[1].set_ylim(2.3, 4.25)
axs[1].text(2e-3, -G0 + 0.03, r"no slip ($\lambda_{s1}=\lambda_{s2}=0$)", fontsize=FS_LEG, va="bottom", color="0.3")
axs[0].legend(loc="lower left", handlelength=3.4, labelspacing=0.3)
for a_, h_ in zip(axs, "ab"):
    panel_letter(a_, h_)
save_figure(fig, "fig4_one_wall_slip")
pdf_check("fig4_one_wall_slip")
