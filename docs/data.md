# Data provenance and formats

The archived input pack is `benchmark-data.zip`. Its files are listed in [data-manifest.json](../data-manifest.json). Run `python verify_data.py` after extraction to verify the file hashes.

The [data license and attribution notice](../DATA_LICENSE.md) specifies the CC BY 4.0 terms for the benchmark data and identifies the sources of reused material.

## Structures and reference energies

`structures/pool.jsonl` contains the 10,000 evaluated alloy structures and the 17 geometric outliers used in the reported sensitivity check. Each JSON line contains the original Li dataset structure ID and initial configuration. `ini.matrix` stores three lattice vectors as rows in Å, `ini.abc` stores fractional coordinates, and `ini.species` gives the elements in the same order. `ef_dft` is the archived formation energy in eV/atom and `vpa_rel` the archived relaxed volume in Å³/atom. `mean_abs_m` is the mean absolute site moment in μB. Tiers 1 and 2 form the benchmark pool. Tier 9 denotes outliers. The cleaning counts and the size of the original outlier set are in `pool_report.json`.

`structures/dft_cells.json` maps each main-pool structure ID to its archived DFT-relaxed lattice matrix. The data were extracted from `hea.2023-04-06.csv`, MD5 `4754d35ac163bb8804ef2f24ace659f7`, in the [Li et al. Zenodo dataset v2](https://doi.org/10.5281/zenodo.10854500) (CC BY 4.0). Cite the [dataset paper](https://doi.org/10.1039/D4TA00982G) as well as the dataset version. `structures/unary.json` includes the archived elemental starting structures and the constructed FCC Cu cell.

To recreate the pool from the upstream CSV and regenerate its fixed split manifest, run the commands below after downloading the versioned CSV. The pool builder records the geometric outlier sample before selection of the 17 high-component SQS used in the paper.

```sh
python scripts/prepare_pool.py hea.2023-04-06.csv rebuilt-pool
python scripts/prepare_splits.py rebuilt-pool/structures.jsonl rebuilt-pool/fixed_splits.json
```

## Prediction and split records

| Directory | Format |
| --- | --- |
| `cohorts/` | JSON files for the 2,055 common panel, 48 threshold structures, 327 ordered pairs, 1,500 fixed-shape structures, 32 optimizer controls, and five fixed validation splits. Each BCC/FCC pair is stored in BCC, FCC order. |
| `predictions/` | One JSONL file per checkpoint and relaxation condition. `e_pa` is total energy in eV/atom, and `vpa` is volume in Å³/atom. Formation energies are computed using the matching `unary:<element>` entries. `rel.matrix` and `rel.abc` store the endpoint geometry. `converged` records the run's convergence flag and `steps` is null when unavailable. |
| `features/` | Initial-structure MACE and ORB arrays in NPZ format. `ids`, `e_pa`, and `feats` share a leading row dimension. |
| `transfer/fixed/` | One NPZ per split, label budget, and draw. `test` contains structure IDs, and `y` and the model arrays are formation energies in eV/atom. The label IDs are in `cohorts/fixed_splits.json`. |
| `transfer/grouped/` | One NPZ per group definition and partition, with `train_ids`, `test_ids`, labels, and the formation energy from each reported method. |
| `matching/` | Archived ordered and SQS similarity-screening decisions against LeMat-Bulk. `match` marks a detected match. `errors` identifies failed comparisons. |
| `provenance/` | Run environment metadata, activation-checkpoint control, and the random generator states for the full-pool bootstraps. |

For matching, the searches used the public [LeMat-Bulk](https://huggingface.co/datasets/LeMaterial/LeMat-Bulk) `compatible_pbe` partition ([dataset DOI](https://doi.org/10.57967/hf/3762)). The historical download used 17 parquet shards. The Hub revision was not recorded. The released matching decisions preserve the exact flags used to report robustness to detected matches. Their interpretation is structural similarity against the archive.

The archived full-pool bootstrap estimates used one shared stream during analysis. The saved PCG64 states reproduce the 2,000 draws used by the reported statistics. The common-panel statistics use 2,500 paired resamples by reduced composition.
