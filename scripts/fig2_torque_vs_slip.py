"""Fig. 2: torque -G versus the velocity slip length lambda_s1 for several lambda_s2 and several Delta_m.

Paper items: Fig. 2a-b, Sect. 4 (monotonic decrease, plateaus (22)), Eq. (22).

Reference case kappa = 2, lambda_m = 2 (Delta_m = 0.5 in panel a, lambda_s2 = 0.05 in panel b).
Panel (a): lambda_s2 = 0, 0.05, 0.5, 5, infinity, the curve lambda_s2 = Delta_m lambda_s1 (grey dashed) and
the plateaus (22) for lambda_s1 -> infinity. Panel (b): Delta_m = 0.01, 0.5, 1, 2, 5, 10.
The curve data are written to data/fig2_torque_*.csv.

Run: python scripts/fig2_torque_vs_slip.py
"""
import numpy as np
import matplotlib.pyplot as plt

from figure_style import (INF, FS_TICK, W2, MM, plot_family, panel_letter, slip_label, save_figure, pdf_check)
from repo_paths import DATA_DIR
from solver_wall_conditions import WallConditionSolution
from solver_four_slip_lengths import G_i

K, DM, LM, LS1, LS2 = 2.0, 0.5, 2.0, 0.1, 0.05

ls = np.logspace(-3, 2, 201)
L2t = [0.0, 0.05, 0.5, 5.0, INF]
D5 = [0.01, 0.5, 1.0, 2.0, 5.0]
D6 = D5 + [10.0]


def minus_G(dm, l1, l2):
    return -WallConditionSolution(K, dm, LM, l1, l2).G_closed()


ys_a = [np.array([minus_G(DM, l, l2) for l in ls]) for l2 in L2t]
rule = np.array([minus_G(DM, l, DM * l) for l in ls])
ys_b = [np.array([minus_G(d, l, LS2) for l in ls]) for d in D6]
plateau = [-G_i(K, DM, LM, l2, l2) for l2 in L2t[:-1]]

np.savetxt(DATA_DIR / "fig2_torque_vs_ls1_lambda_s2_family.csv", np.column_stack([ls] + ys_a), delimiter=",",
           header="ls1," + ",".join(f"-G(ls2={l2:g})" for l2 in L2t), comments="")
np.savetxt(DATA_DIR / "fig2_torque_vs_ls1_rule_curve.csv", np.column_stack([ls, rule]), delimiter=",",
           header="ls1,-G(ls2=Dm*ls1)", comments="")
np.savetxt(DATA_DIR / "fig2_torque_vs_ls1_Dm_family.csv", np.column_stack([ls] + ys_b), delimiter=",",
           header="ls1," + ",".join(f"-G(Dm={d:g})" for d in D6), comments="")

print("Fig. 2a plateaus -G_i(ls2) (ls1 -> infinity): " + ", ".join(
    f"ls2={l2:g}: {p:.5f} (curve at ls1=100 / plateau = {e / p:.3f})"
    for l2, p, e in zip(L2t, plateau, [y[-1] for y in ys_a[:-1]])))
print(f"Fig. 2: no-slip torque G0 = {-minus_G(DM, 0.0, 0.0):.6f} (reference Delta_m = 0.5)")
print("Fig. 2b: no-slip torques -G0 for Delta_m = " + ", ".join(f"{d:g}: {minus_G(d, 0.0, 0.0):.4f}" for d in D6))

fig, axs = plt.subplots(1, 2, figsize=(W2, 68 * MM), layout="constrained")
ax = axs[0]
plot_family(ax, ls, ys_a, [slip_label(r"\lambda_{s2}", l) for l in L2t])
ax.plot(ls, rule, color="0.55", lw=1.5, ls="--", label=r"$\lambda_{s2}=\Delta_m\lambda_{s1}$")
XP = (2.2e2, 5.0e2)   # plateau markers right of 10^2, where the curves end
for p in plateau:
    ax.plot(XP, [p, p], color="k", lw=0.8)
ax.axvline(1e2, color="0.5", lw=0.5, ls=":")
ax.text(np.sqrt(XP[0] * XP[1]), plateau[0] * 1.22, r"$\infty$", ha="center", va="bottom", fontsize=FS_TICK)
ax.set_xlim(1e-3, 7e2)
ax.legend(loc="lower left", labelspacing=0.25)
ax = axs[1]
plot_family(ax, ls, ys_b, [rf"$\Delta_m={d:g}$" for d in D6])
ax.legend(loc="lower left", labelspacing=0.25, ncol=2, columnspacing=1.0)
ax.set_xlim(1e-3, 1e2)
for a_, h_ in zip(axs, "ab"):
    a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel(r"$\lambda_{s1}$"); a_.set_ylabel(r"$-\bar G$")
    panel_letter(a_, h_)
axs[0].set_ylim(1e-2, 6); axs[1].set_ylim(5e-2, 40)
for a_ in axs:
    a_.tick_params(axis="x", which="major", pad=7)
save_figure(fig, "fig2_torque_vs_slip")
pdf_check("fig2_torque_vs_slip")
