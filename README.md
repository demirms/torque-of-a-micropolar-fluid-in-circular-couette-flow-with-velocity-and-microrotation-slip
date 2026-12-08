# Code and data: Torque of a micropolar fluid in circular Couette flow with velocity and microrotation slip

Python scripts, recorded outputs and figure data for the paper

> M. Ş. Demir, *Torque of a micropolar fluid in circular Couette flow with velocity and microrotation slip*, Journal of the Brazilian Society of Mechanical Sciences and Engineering (under review, revised version). Archived release: DOI [DOI].

## What the paper is about

The paper solves the steady flow of a micropolar fluid between a rotating inner cylinder and a fixed outer cylinder in closed form, with independent Navier-type slip of the velocity and of the microrotation at each wall. It derives the torque, its limits for perfect velocity slip and for couple-stress-free walls, an explicit asymptotic torque formula for large ratios of the cylinder radius to the internal length, and a slip-sensitivity identity for the torque. It then applies the results to the two-radius slip correction of Couette viscometry. Every figure, table and computed number of the paper can be traced to a script through the tables below.

## Installation

```
pip install -r requirements.txt
```

Python 3.12 is required. The recorded outputs were produced with Python 3.12.10, NumPy 2.5.3, SciPy 1.18.1, SymPy 1.14.0, mpmath 1.3.0, Matplotlib 3.11.2 and PyMuPDF 2.1 on Windows 10. PyMuPDF is used only for a size check of the written figure PDFs and for the optional part (B) of `check_numerical_weng_no_slip.py`.

## How to run

All commands are run from the repository root.

```
python run_all.py                    # quick scripts (about 15 minutes), console output -> outputs/<script>.txt
python run_all.py --heavy            # quick scripts, then the four heavy scripts (about 45 minutes more with one worker; the last one may exceed 20 minutes)
python run_all.py --only fig2_torque_vs_slip fig3_torque_map_regimes
python scripts/fig2_torque_vs_slip.py   # one script on its own, console output on screen
```

Scripts run one after the other (one process at a time, `OPENBLAS_NUM_THREADS=1`). The order in `run_all.py` matters, because some scripts read the data or the recorded output of an earlier one (for example `fig5_two_radius_slip` before `results_identifiability_two_radii`). Heavy scripts (not in the quick list): `check_symbolic_large_lm_asymptotics` (about 8 min), `check_symbolic_variational_identity` (about 6 min), `results_identifiability_two_radii` (about 13 min) and `check_numerical_wall_dissipation_extended` (more than 20 min with one worker; option `--workers N`, default 1).

## Layout

```
scripts/     Python scripts (solvers, figures, checks) and two helper modules (repo_paths.py, figure_style.py)
data/        CSV data written and read by the scripts (figure data and tables)
figures/     Figs. 1-5 of the paper (PDF vector graphics and 600 dpi PNG)
outputs/     recorded console output of every script (<script>.txt)
run_all.py   runs the scripts and records their output
```

Large intermediate scan tables (`data/results_asymptotic_validity_wide.csv`, `data/results_asymptotic_slip_range.csv`) are not kept in the repository; their scripts regenerate them, and the numbers they support are in `outputs/`.

## Naming scheme

| Prefix | Content |
|---|---|
| `solver_` | importable closed-form solvers (modules) |
| `fig<N>_`, `tab<N>_` | script that produces Fig. N or Table N of the paper (figure file in `figures/` has the same stem) |
| `results_` | numbers quoted in the text of the paper |
| `check_symbolic_` | SymPy or mpmath checks of derivations |
| `check_numerical_` | numerical verification (collocation, limits, power balance, comparison with a published closed form) |

## Figures

| Paper | File | Script |
|---|---|---|
| Fig. 1 | `figures/fig1_schematic.pdf`, `.png` | `fig1_schematic.py` |
| Fig. 2 | `figures/fig2_torque_vs_slip.pdf`, `.png` | `fig2_torque_vs_slip.py` |
| Fig. 3 | `figures/fig3_torque_map_regimes.pdf`, `.png` | `fig3_torque_map_regimes.py` |
| Fig. 4 | `figures/fig4_one_wall_slip.pdf`, `.png` | `fig4_one_wall_slip.py` |
| Fig. 5 | `figures/fig5_two_radius_slip.pdf`, `.png` | `fig5_two_radius_slip.py` |

Table 1 of the paper (closest studies) is a literature summary and is not computed. Table 2 (benchmark values) is produced by `tab2_benchmark_values.py`.

## Scripts and the paper items they support

The run times are those of the recorded run (8 GB laptop, one process).

### Solvers (importable modules)

| Script | What it does | Paper items | Run time |
|---|---|---|---|
| `solver_closed_form.py` | Closed-form solution of the micropolar annular Couette flow with velocity and microrotation slip: scaled Bessel basis, constants C1..C4, fields and torque; imported by most scripts. | Eqs. (17)-(19), Eq. (20), Eq. (21), Sect. 3.1 | 1 s |
| `solver_four_slip_lengths.py` | Closed-form solver with four independent slip lengths (lambda_s1,i, lambda_s1,o, lambda_s2,i, lambda_s2,o); reproduces the no-slip torque -4.0719 and is imported by the figure and table scripts. | Eqs. (19), (21)-(24), (30), Sect. 3.1, Sect. 3.3, Table 2 | 1 s |
| `solver_slip_grid.py` | Vectorised closed-form solver of the linear system (19) over a grid of slip lengths (lambda_s1, lambda_s2). | Eq. (19), Eq. (21), Eq. (27)-(28) (power shares), data of Fig. 3. |  |
| `solver_wall_conditions.py` | Closed-form solver for the generalised microrotation wall condition psi_w = chi Omega_w + n omega (wall rotation, zero microrotation, spin) with an optionally rotating outer cylinder; imported module. | Eq. (19), Sect. 2 (family of wall conditions chi, n), Sect. 4 (comparison of wall conditions) | 1 s |

### Figures and tables

| Script | What it does | Paper items | Run time |
|---|---|---|---|
| `fig1_schematic.py` | Draws Fig. 1, the geometry of the Couette cell with the velocity and microrotation slip conditions at both walls. | Fig. 1 (conditions of Eq. (10)). Schematic only; no numerical data. | 3 s |
| `fig2_torque_vs_slip.py` | Fig. 2: torque -G versus the velocity slip length lambda_s1 for several lambda_s2 and several Delta_m. | Fig. 2a-b, Sect. 4 (monotonic decrease, plateaus (22)), Eq. (22). | 6 s |
| `fig3_torque_map_regimes.py` | Fig. 3: torque map over (lambda_s1, lambda_s2) and map of the largest share of the input power. | Fig. 3a-f, Eq. (27) (power shares), Sect. 4 (no-slip torques -4.0719, -8.2198, -16.4624; slip regimes), Conclusion 5. | 5 s |
| `fig4_one_wall_slip.py` | Fig. 4: torque -G with slip at the inner wall only, the outer wall only and both walls. | Fig. 4a-b, Sect. 4 (inner-wall dominance, small-slip ratios 5.7 and 25, perfect-slip limits 0.084 and 0.112), Conclusion 5, Eq. (30). | 6 s |
| `fig5_two_radius_slip.py` | Two-radius (Mooney-type) slip analysis of a micropolar fluid: Newtonian recovery to 1e-12, extracted viscosity and slip length, b_lim of Eq. (32) for 64 parameter sets, and Fig. 5. | Fig. 5, Eqs. (31)-(32), Sect. 4 (two-radius viscometry), Conclusion 4. | 5 s |
| `tab2_benchmark_values.py` | Benchmark values of Table 2 (cases K1-K3) in 40-digit arithmetic (mpmath), compared with the double-precision closed form and a collocation solution. | Table 2, Sect. 3.3 (benchmark values, differences 3.4e-15 and 1.8e-12). | 3 s |

### Numbers quoted in the text

| Script | What it does | Paper items | Run time |
|---|---|---|---|
| `results_asymptotic_slip_range.py` | Accuracy of the asymptotic formula (25) as a function of the velocity slip length: 1 % thresholds, the condition h^2 lambda_s1/q <= 0.03 and the leading-order no-slip excess. | Sect. 4 (accuracy of Eq. (25): q(kappa-1) > 15.5 and 195, h^2 lambda_s1/q <= 0.03 for lambda_s1 up to 10), Sect. 3.1 (leading-order no-slip excess and plateau expansion), Conclusion 3. | 24 s |
| `results_asymptotic_validity_wide.py` | Error of the asymptotic torque (25)-(26) against the exact torque on an extended grid (Delta_m <= 10, 0 <= lambda_s2 <= infinity) and the decision rule of Sect. 4. | Sect. 4 (validity of Eq. (25): q(kappa-1) > 20 and h^2 lambda_s1/q <= 0.03 for Delta_m up to 10, lambda_m up to 1e4, microrotation slip from zero to infinity; decision rule), Conclusion 3. | 89 s |
| `results_identifiability_two_radii.py` | Identifiability of the slip lengths b1, b2 from torque data at two or more radii, and the effect of torque noise, from the two-radius slip correction. | Sect. 4, paragraph after Eq. (32) (b1-b2 correlation below -0.99 for R >= 30 l; std(b_ext) ~ 2 sqrt(2) sigma R/(c_M l), 0.19 l for R ~ 200 l, kappa = 2, sigma = 0.1 %; five radii from 10 l to 1000 l do not determine b2). | heavy, 13 min |
| `results_internal_length_water.py` | Internal length of water from the molecular-dynamics values of Hansen et al. (2011, Table I), l = 1.7 nm at 328 K, with the mapping of their coefficients to the micropolar ones. | Sect. 4 (internal length of water, 1.7 nm at 328 K). | 2 s |
| `results_large_lm_narrow_gap.py` | Exact torque at large lambda_m and in narrow gaps versus the asymptotic formula (25): validity q(kappa-1) > 15.5 (195 for the leading term), plateau 0.017 %, slip reduction 0.39 %, wall-condition differences 2.7 % and 12.5 %. | Sect. 4 (accuracy of Eq. (25), narrow gaps), Eq. (25), Conclusions 2 and 3. | 7 s |
| `results_physical_parameters.py` | Converts published property and geometry data to the parameters of the paper: internal length 70.7 um, lambda_m of about 200 and 8e6 for a 14 mm cell, slip lengths 1e-7 to 1e-4, lambda_m = 12.7 for the geometry of Weng et al. | Sect. 4 (internal length of the model suspension and of water, lambda_m of real devices, range of lambda_s1). | 0 s |
| `results_plateau_and_linear_torque.py` | Further numbers of Sect. 4: plateau 38.0 % at lambda_m = 0.5, finite inner/outer ratio 4.6, linear versus exact torque -2.474 and -2.930, maximum reduction 18.1 %, and the verification numbers read from recorded outputs. | Sect. 4 (plateau 5.6 % and 38.0 % of the no-slip torque, Eq. (22); linear form of Eq. (30) -2.474 versus exact -2.930; finite-slip inner/outer ratio 4.6; maximum reduction 18.1 %, Eq. (24)); Sect. 3.3 (4.6e-14, 6.3e-14, 7.5e-12); Conclusion 2. | 1 s |
| `results_reference_case_numbers.py` | Derived numbers of Sect. 4 for the reference case (percentages, ratios, apparent viscosity) evaluated from the closed-form solvers, and the no-slip comparison with Weng et al. read from its recorded output. | Sect. 4 (plateau 5.6 %, maximum reduction by microrotation slip 18.1 %, small-slip coefficients 14.86 and 2.23 with ratio 6.7, boundary 0.31, share 0.18, one-wall ratios 5.7, 25, 0.084, 0.112, wall-condition differences 14.5 %, 22.2 %, 1.35 %, apparent viscosities 1.527, 1.099, 1.250); Sect. 3.3 (agreement 4.6e-14 with Weng et al.); Conclusions 2 and 5. | 2 s |
| `results_small_slip_statements.py` | Checks the monotonicity of the torque over 211 806 cases, the plateaus under perfect velocity slip, and the small-slip coefficients 14.86 and 2.23 with their ratio range 2.3 to 174. | Fig. 2a (monotonic decrease of /G/ with both slip lengths, Eq. (30)), plateau values (5.6 % and 38.0 %, Eq. (22)), small-slip expansion G = G0 + 14.86 lambda_s1 + 2.23 lambda_s2 and coefficient ratio 6.7 (range 2.3 to 174), Sect. 4. | 2 s |
| `results_wall_condition_comparison.py` | Compares the three microrotation wall conditions (zero, spin psi_w = omega/2, wall rotation): torque differences 14.5 % and 22.2 %, inner-wall velocity difference 1.35 %. | Sect. 4 (comparison of wall conditions: 14.5 %, 22.2 %, 1.35 %). | 1 s |
| `results_wall_condition_outcomes.py` | Dependence of the results (plateau, apparent slip length, monotonicity) on the microrotation wall condition. | Sect. 4 (wall-condition paragraph: plateau absent under zero wall microrotation and the spin condition, reduction factor 1/(kappa^2-kappa+1) of the apparent slip length, torque +0.474 for co-rotating cylinders, monotonicity), Sect. 3.2, Conclusions 1, 2 and 4. | 50 s |

### Symbolic checks

| Script | What it does | Paper items | Run time |
|---|---|---|---|
| `check_symbolic_closed_form.py` | SymPy substitution checks of the dimensionless problem, the closed-form solution, the torque -(2+Delta_m) C4 and the Newtonian slip limit (-8/3 for kappa=2). | Eqs. (11)-(15), Eq. (16), Eqs. (17)-(18), Eq. (20), Eq. (21), Eq. (24), Eq. (27), Sect. 3.1, Sect. 3.3 | 8 s |
| `check_symbolic_field_equations.py` | Independent SymPy check of the field equations: constitutive equations in index notation, stress and couple-stress components (7) for the azimuthal flow (6), balance equations (4)-(5), (9) and the reduced equations (13). | Eqs. (1)-(2), Eqs. (3)-(5), Eq. (6), Eq. (7), Eq. (8), Eq. (9), Eqs. (13) (Sect. 2, Sect. 3.2, Sect. 3.3) | 3 s |
| `check_symbolic_identity_plane_couette.py` | Check of the slip-sensitivity identity (30) in a second geometry, plane Couette flow with four independent slip lengths. | Sect. 3.2 (statement that identity (30) is not specific to circular Couette flow; response-letter check), Eq. (30), Eq. (29) | 44 s |
| `check_symbolic_large_lm_asymptotics.py` | Large-lambda_m layer asymptotics of the torque: the explicit torque-slip formula (25)-(26), the expansion of L_q and the no-slip excess, with SymPy residuals and numerical checks. | Eqs. (25)-(26), expansion of L_q (Eq. (22)) and no-slip excess in Sect. 3.1, Sect. 3.3, Sect. 4 (other wall conditions), Conclusion 3 | heavy, 7 min |
| `check_symbolic_literature_equivalences.py` | SymPy equivalences with the cited sources: Weng et al. (2009) parameters versus q and a, the Newtonian slip torque of Yoshimura and Prud'homme versus Eq. (24), and the geometry lambda_m = 12.7. | Sect. 3.3 (parameter mapping of Weng et al.: Delta_m = 2 eta_v/(1-eta_v), lambda_m^2 = (2 eta_v/eta_s) zeta^2/(1-zeta)^2, kappa = 1/zeta), Eq. (24) with Delta_m = 0 (Newtonian slip torque), Eq. (16) (a = Delta_m/(1+Delta_m)), Eq. (17) (q), Sect. 4 (lambda_m = 12.7 for R = 0.9 mm, gap 0.1 mm; lambda_m about 200 and 8e6 for R = 14 mm) | 2 s |
| `check_symbolic_perfect_slip_limits.py` | Derives and checks the perfect-slip limits: torque plateau G_inf,1 with the couple resistance L_q, and the couple-stress-free limit G_inf,2 (35 SymPy checks). | Eqs. (22)-(23), Eq. (24), Sect. 3.1, Sect. 3.3, Conclusion 2 | 93 s |
| `check_symbolic_slip_sensitivity.py` | Linear system (19) with separate slip lengths at the two walls; limits and the adjoint-system derivation of the slip-sensitivity identity (30), symbolically. | Eq. (19), Eqs. (22)-(24), Eq. (30), Sect. 3.1, Sect. 3.2, Sect. 3.3, Conclusion 1 | 111 s |
| `check_symbolic_torque_invariant.py` | Symbolic check that the general solution (17) satisfies the field equations (13) and that the torque invariant (20) equals -(2+Delta_m) C4. | Eq. (13), Eq. (17), Eqs. (20)-(21), Sect. 3.1 | 4 s |
| `check_symbolic_two_radius_limit.py` | SymPy checks of the limit slip length b_lim (32) extracted by a two-radius analysis, the values -0.13 l and 0.10 l, and the Newtonian form of identity (30). | Eq. (30), Eq. (31), Eq. (32), Sect. 4 (two-radius slip correction), Conclusion 4 | 3 s |
| `check_symbolic_two_radius_limit_wall_conditions.py` | Symbolic limit b_lim of the two-radius slip length for three microrotation wall conditions (wall rotation, zero wall microrotation, spin condition). | Eqs. (25)-(26), Eqs. (31)-(32), Sect. 4 (other wall conditions: factor 1/(kappa^2-kappa+1) for zero wall microrotation; no negative apparent slip for the spin condition) | 4 s |
| `check_symbolic_variational_identity.py` | Checks the variational derivation of the slip-sensitivity identity (30): natural boundary conditions of the functional (29), Euler-Lagrange residuals, minimum = input power and envelope-theorem derivatives in 40-digit arithmetic. | Eq. (27), Eq. (29), Eq. (30), Sect. 3.2, Sect. 3.3, Conclusion 1 | heavy, 5 min |
| `check_symbolic_wall_condition.py` | SymPy check of the generalised microrotation wall condition (wall rotation, zero, spin): dimensionless rows of the boundary conditions, limits, objectivity and the wall dissipation. | Eq. (10), Eq. (13), Eq. (15), Eqs. (16)-(19), Eq. (24), Eqs. (27)-(28), Sect. 2 (wall conditions psi_w = chi Omega_w + n omega), Sect. 4 (other wall conditions) | 3 s |
| `check_symbolic_wall_thermodynamics.py` | Wall-condition thermodynamics: wall dissipation as a sum of squares for the wall-rotation reference, rigid co-rotation torque (+0.474 for zero wall microrotation) and uniqueness of the solution (null space = rigid rotation). | Sect. 2 (Eq. (10) and the wall conditions psi_w = chi Omega_w + n omega; dissipation function, non-negativity conditions; wall dissipation as a sum of squares), Eqs. (19)-(21), Eqs. (27)-(28), Sect. 3.1 (uniqueness), Sect. 3.2, Sect. 4 (other wall conditions, +0.474) | 6 s |

### Numerical checks

| Script | What it does | Paper items | Run time |
|---|---|---|---|
| `check_numerical_bvp_closed_form.py` | Solves the field equations (13) with the slip conditions (15) by scipy solve_bvp (tolerance 1e-10) and by Chebyshev-Gauss-Lobatto collocation and compares them with the closed form; also imported as a module. | Eqs. (13), (15), (21), Sect. 3.3 (verification against two numerical solutions) | 21 s |
| `check_numerical_bvp_four_slip_lengths.py` | solve_bvp check of the solution with four unequal slip lengths: 30 random parameter sets, torque agreement 1.1e-13. | Sect. 3.3, Eq. (21), Eqs. (22), (24), Eq. (30) | 5 s |
| `check_numerical_bvp_wall_conditions.py` | Numerical check of the generalised wall condition (five conditions x eight parameter sets) with solve_bvp and Chebyshev collocation; also imported as a module. | Sect. 2 (family of wall conditions chi, n), Sect. 3.3 (numerical verification), Sect. 4 (comparison of wall conditions) | 8 s |
| `check_numerical_collocation_vs_closed_form.py` | Closed form versus two numerical solutions for six independent pairs (lambda_s1, lambda_s2). | Sect. 3.3 (differences of at most 6.3e-14 for solve_bvp and 7.5e-12 for Chebyshev collocation). | 2 s |
| `check_numerical_limit_cases.py` | Newtonian and no-slip limits of the closed form, including the classical torque -2 kappa^2/(kappa^2-1) = -8/3. | Eq. (24), Sect. 3.1 (limiting cases) | 1 s |
| `check_numerical_limits_and_sensitivities.py` | Numerical check of the perfect-slip limits and of the torque map; slip sensitivities (30) against central finite differences (9.3e-9). | Eqs. (22)-(24), Eq. (30), Sect. 3.3, Conclusion 1 | 7 s |
| `check_numerical_power_balance.py` | Power balance: input power -G equals bulk plus wall dissipation (relative difference <= 1.6e-16) and the bulk dissipation is non-negative. | Eqs. (27)-(28), Sect. 3.2 | 3 s |
| `check_numerical_power_balance_four_slip_lengths.py` | Power balance with separate slip lengths at each wall: Fig. 4 curves, 20 000 random sets and 768 corner cases. | Eqs. (27)-(28), Sect. 3.2, Fig. 4 | 112 s |
| `check_numerical_power_balance_scans.py` | Power balance (27) over the parameter scans (80 688 cases): positive input power, non-negative bulk and wall terms, closure within 2.0e-12. | Eq. (27), Sect. 3.2 | 5 s |
| `check_numerical_pressure.py` | Pressure from the radial momentum balance: Gauss-Legendre quadrature of the closed-form field versus direct integration of dP/dr, and the Newtonian no-slip closed form. | Sect. 2 (pressure from the radial momentum balance, below Eq. (13)) | 2 s |
| `check_numerical_torque_invariance.py` | Torque invariance: r^2 T + g r psi' evaluated at r = 1, 1.5, kappa from analytical and numerical fields equals -(2+Delta_m) C4. | Eqs. (20)-(21), Sect. 3.3 | 2 s |
| `check_numerical_wall_dissipation_extended.py` | Extended wall-dissipation scan for five microrotation wall conditions and four outer-cylinder rotation ratios on three grids; sign of the wall dissipation and co-rotation torques. | Sect. 3.2 (wall dissipation of indefinite sign for zero wall microrotation and spin conditions; sum of squares for the wall-rotation condition); Sect. 4 (co-rotation torque +0.474 for zero wall microrotation; torque increasing with microrotation slip in part of the parameter range); response-letter checks, Sects. 3.2 and 4. | heavy, see Reproducibility |
| `check_numerical_wall_dissipation_sign.py` | Power balance and sign of the wall dissipation for each microrotation wall condition over 8820 parameter sets; co-rotation torque +0.474 for zero wall microrotation. | Eqs. (27)-(28) (power balance); Sect. 3.2 (wall dissipation of indefinite sign for zero wall microrotation and spin conditions below half the vorticity); Sect. 4 (co-rotation torque +0.474 for zero wall microrotation, torque increasing with microrotation slip in part of the parameter range). | 180 s |
| `check_numerical_weng_no_slip.py` | No-slip limit of the closed-form solution compared with the base flow of Weng, Chen and Chang (2009), the closed form coded literally, and optionally their figure digitised from a user-supplied PDF. | Sect. 3.3 (agreement with the closed form of Weng et al. to within 4.6e-14, cases A1 and A2 of their Table 1); response-letter checks, Sect. 3.3. | 1 s |

`check_numerical_weng_no_slip.py` has an optional part (B) that compares with a digitised figure of the published paper; it runs only if the PDF is supplied by the user (`--weng-pdf PATH` or environment variable `WENG_PDF`) and is skipped otherwise. No publisher PDF is included in this repository.

## Reproducibility

The SHA-256 checksum of every script that produced the recorded outputs is listed in `SHA256SUMS.txt`; `sha256sum -c SHA256SUMS.txt` confirms that the scripts are unchanged.

All scripts of the repository were run one at a time from the repository root, and their console output was recorded in `outputs/`. Of the 47 runnable scripts, 46 finished without error and without warnings (one script, `results_identifiability_two_radii.py`, prints four harmless `RuntimeWarning: invalid value encountered in sqrt` messages for rank-deficient cases, which yield NaN entries). Numbers in the recorded outputs agree with the numbers printed in the paper, with these exceptions, which are round-off-limited quantities:

* Chebyshev collocation (N = 32) against the closed form (`check_numerical_collocation_vs_closed_form.py`): the largest difference is 1.8e-11 in this recording; the collocation matrix amplifies round-off, and the value depends on the numerical library build. The `solve_bvp` differences (6.3e-14) are reproduced exactly.
* Closure of the power balance over the parameter scans (`check_numerical_power_balance_scans.py`): worst relative closure 2.2e-12.
* Central-difference check of the sensitivities (30) (`check_numerical_limits_and_sensitivities.py`): largest relative difference 9.4e-09.

The figures `figures/fig1_schematic.pdf` to `fig5_two_radius_slip.pdf` are vector-identical to the figures of the paper (same page size, same drawing paths, same text).

Two scripts depend on run time or resources: the Monte Carlo part (c2) of `results_identifiability_two_radii.py` stops after a fixed time budget of 780 s, so the number of completed cases (4 of 32 in the recorded run) depends on the machine; its analytical parts do not. `check_numerical_wall_dissipation_extended.py` (one worker) did not finish within a 20-minute limit on the recording machine; an earlier run with four processes needed 8 to 12 minutes. Its output in `outputs/` is therefore incomplete; the closely related `check_numerical_wall_dissipation_sign.py` (8820 parameter sets) is complete.

## Citation

Please cite the paper and the archived release (see `CITATION.cff`). Preferred citation: M. Ş. Demir, *Torque of a micropolar fluid in circular Couette flow with velocity and microrotation slip*, Journal of the Brazilian Society of Mechanical Sciences and Engineering, 2026, DOI [DOI].

## Licence

MIT (see `LICENSE`).
