# Figure and table index

All numerical files below are produced by `python reproduce.py` under `outputs/metrics/` unless a source path is given. Energy errors and regret in the output are expressed in meV/atom. Recall values are fractions unless the field name specifies percent.

| Item | Source |
| --- | --- |
| Fig. 1 | `assets/fig01_benchmark_workflow.pdf`, supplied illustration |
| Fig. 2 | `common_panel.json` → `screening`, `orb_controls.json` → `orb_omat`, `screening_and_relaxation.json` → `screening` |
| Fig. 3 | `common_panel.json` and `orb_controls.json` → `bcc_fcc`. Scatter points are differences of per-atom endpoint energies at each pair in `data/cohorts/common_panel.json` |
| Fig. 4 | `screening_and_relaxation.json` → `convergence` and `common_panel.json` / `orb_controls.json` → `threshold_48` |
| Fig. C.1 | `screening_and_relaxation.json` → `pairs.risk_curve.ORB-OMAT`, with markers from `pairs.risk` |
| Table 1 | `data/structures/pool_report.json`, `data/cohorts/`, `common_panel.json` → `coverage`, and split sizes from `data/transfer/grouped/` |
| Table 2 | [Model protocols](models.md) and `data/provenance/` |
| Table 3 | `common_panel.json` → `zero_label`, `screening`, and `bcc_fcc`. The ORB-OMAT row is in `orb_controls.json` → `orb_omat` (including `geometry_and_errors`). Panel C is in `full_pool.json` → `full_pool` |
| Table 4 | `common_panel.json` and `orb_controls.json` → `threshold_48` (A), `full_pool.json` → `threshold_comparison` (B), `screening_and_relaxation.json` → `convergence` (C). The FIRE implementation comparison is in `orb_controls.json` → `orb_omat.optimizer_control` |
| Table A.1 | `data/structures/unary.json` for DFT and the input structures. `screening_and_relaxation.json` → `unary` for the checkpoints |
| Table A.2 | `screening_and_relaxation.json` → `screening.high_component` and `screening.ridge_reduced_composition_300`. The `hits` entries are counts at budgets 50, 75, and 100 |
| Table B.1 | `fixed_transfer.json` → each split's 1,000-label (A) and 300-label (B) results |
| Table B.2 | `grouped_transfer.json`, where each metric is the mean and sample standard deviation across five partitions |
| Table B.3 | `screening_and_relaxation.json` → `group_checks.per_split` |
| Table C.1 | `common_panel.json` → `threshold_48` |
| Table C.2 | `orb_controls.json` → `ordered_magnetic_fixed_effects` |

Table 4A and 4C hold the loose-threshold elemental reference fixed at both thresholds. Table 4B uses separate elemental references. The full-pool deformation strata in the Results are in `full_pool.json` → `orb_cell_shape`. Appendix C's advance-warning diagnostic uses the fixed reference and is in `screening_and_relaxation.json` → `strain`.

On the archived data, the 827-candidate ORB-MPA retrieval recovers 30 targets before relaxation and 47 after relaxation at 75 reviews. ORB-OMAT orders 37 of the 55 BCC/FCC pairs below 5 meV/atom correctly. The ORB-MPA cell-constraint interaction is +5.22 meV/atom over 1,500 structures and +5.17 meV/atom over the 1,473 endpoints converged under all four conditions.
