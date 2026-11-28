# Pretrained interatomic potentials for base-metal alloy screening

Reproduction materials for *Evaluating pretrained interatomic potentials for base-metal alloys: Screening budgets, BCC/FCC energy ranking, and cell-shape effects*.

The benchmark evaluates five pretrained checkpoints against archived DFT for alloys in Al–Co–Cr–Cu–Fe–Mn–Ni–Si. It covers retrospective low-energy screening, same-composition BCC/FCC energy ranking, and the effect of cell constraints and force thresholds on energy agreement with DFT.

## Recompute the figures and tables on CPU

Use this workflow to check the reported metrics from the archived DFT references and per-structure model predictions. It runs on a CPU with Python 3.12. Download `benchmark-data.zip` from [release v1.0.0](https://github.com/ydon0079/base-metal-alloy-mlip-benchmark/releases/tag/v1.0.0) and place it beside this README. Skip extraction if `data/` is already present.

```sh
python -m pip install -r requirements.txt
python -m zipfile -e benchmark-data.zip .
python verify_data.py
python reproduce.py
```

The figures are written to `outputs/figures/`. Fig. 1 is the supplied workflow illustration. Fig. 2–4 and C.1 are generated as vector PDFs and 300 dpi PNGs. Numerical inputs for the tables appear in `outputs/metrics/`. See the [figure and table index](docs/results.md) for the corresponding files and fields.

`python reproduce.py --refit-grouped` additionally refits the group-disjoint transfer models from their archived frozen embeddings. To use a different location, pass `--data PATH` or `--out PATH`. Figure text uses Arial when available, with sans-serif fallbacks on other systems.

## Rerun MLIP relaxations on CUDA

Use this workflow to generate new model predictions from the initial structures. Set up a CUDA-enabled PyTorch environment for the checkpoint and optimizer you want to run. The package versions and checkpoint settings are listed in the [model protocols](docs/models.md) and `data/provenance/`.

For a first run, the ORB-MPA TorchSim control contains 32 alloy structures and eight elemental reference structures.

```sh
python scripts/relax_structures.py orb_mpa_torchsim_control_f005 --out scratch/orb_mpa_torchsim_control_f005.jsonl
```

Compare the new JSONL with `data/predictions/orb_mpa_torchsim_control_f005.jsonl` by structure ID. `python scripts/relax_structures.py --help` lists the other stages, including the full panels. To recompute figures and metrics from new predictions, replace the corresponding prediction files in a separate copy of `data/` and point `reproduce.py --data` to that copy.

## Files

| Path | Contents |
| --- | --- |
| `reproduce.py` | CPU analysis and figure entry point |
| `scripts/` | Benchmark metrics, prediction analysis, plotting, and selected model and preprocessing entry points |
| `assets/` | Workflow illustration from the paper |
| `data/` | Benchmark structures, cohort IDs, elemental references, stored predictions, split records, and provenance |
| `data-manifest.json` | Byte counts and SHA-256 hashes of the archived inputs |

## Sources and reuse

The project's source code and associated software documentation, including the source tagged `v1.0.0`, are licensed under [MIT](LICENSE). The original benchmark data in the Release archive are licensed under CC BY 4.0. See the [data license and attribution notice](DATA_LICENSE.md) for reuse terms and upstream credits.

The reference structures and DFT energies derive from the [Li et al. DFT dataset, version 2](https://doi.org/10.5281/zenodo.10854500), licensed under CC BY 4.0. Cite the [accompanying article](https://doi.org/10.1039/D4TA00982G) when using the reference dataset. The LeMat-Bulk search uses the `compatible_pbe` partition. The archive includes the original per-ID matching decisions for the reported sensitivity analysis. See [data provenance and file formats](docs/data.md) and [model protocols](docs/models.md) for citation and version details.
