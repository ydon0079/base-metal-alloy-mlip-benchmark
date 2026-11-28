# Model and optimizer protocols

| Label | Checkpoint | Relaxation |
| --- | --- | --- |
| EquiformerV3 | [OAM gradient checkpoint directory](https://huggingface.co/mirror-physics/equiformer_v3/tree/ca3ce91a7109ecce14cd198b67616a9b290ef64a/checkpoint) | ASE FIRE and Fréchet cell filter |
| ORB-MPA | [`orb-v3-conservative-inf-mpa`](https://github.com/orbital-materials/orb-models/blob/v0.7.0/orb_models/forcefield/pretrained.py) | TorchSim FIRE and Fréchet cell filter |
| ORB-OMAT | [`orb-v3-conservative-inf-omat`](https://github.com/orbital-materials/orb-models/blob/v0.7.0/orb_models/forcefield/pretrained.py) | TorchSim FIRE and Fréchet cell filter |
| MACE-MPA-0 | [`medium-mpa-0`](https://github.com/ACEsuit/mace-foundations/releases/tag/mace_mpa_0) | TorchSim FIRE and Fréchet cell filter |
| CHGNet | [`0.3.0` checkpoint](https://github.com/CederGroupHub/chgnet/blob/v0.4.2/chgnet/pretrained/0.3.0/README.md) | CHGNet StructOptimizer |

Cite the corresponding model articles when reusing the benchmark results. [EquiformerV3](https://doi.org/10.48550/arXiv.2604.09130), [Orb-v3](https://doi.org/10.48550/arXiv.2504.06231), [MACE-MPA-0](https://doi.org/10.1063/5.0297006), [CHGNet](https://doi.org/10.1038/s42256-023-00716-3).

The loose and tight force thresholds are 0.05 and 0.01 eV/Å. All relaxation stages use a 500-step cap. The TorchSim convergence check includes cell forces. The fixed-shape ORB-MPA stage permits atomic relaxation and isotropic volume scaling. ORB uses `float32-high` with compilation disabled. MACE evaluates in float32. The optimizer control also runs ORB-MPA through ASE FIRE at the loose threshold.

Use the environment record for the corresponding job in `data/provenance/` to choose Python, CUDA and package versions. For EquiformerV3, install the [FAIR-Chem fork at the archived commit](https://github.com/atomicarchitects/equiformer_v3/tree/a7300c58df683dc99cb48027d5bfd4c887486c48) and use the OAM checkpoint with SHA-256 `429ccded98163122e7ba588d78e2441653f37f3e091e106c432807fe373c8f98`. The threshold jobs used activation checkpointing where indicated by the corresponding environment record. The recorded single-structure numerical comparison is in `equiformer_activation_checkpointing.json`.

An optional CUDA entry point re-runs one stage on the initial structures corresponding to the archived prediction IDs.

```sh
python scripts/relax_structures.py orb_hydro_f005 --out scratch/orb_hydro_f005.jsonl
python scripts/relax_structures.py eqv3_oam_f001 --checkpoint omat24-mptrj-salex_gradient.pt --checkpoint-activations --out scratch/eqv3_oam_f001.jsonl
```

Use `python scripts/relax_structures.py --help` for the other stages. The input archive contains the original prediction files used by the paper. Re-running on a different accelerator or with different batching can produce small numerical differences. The CPU result workflow was checked against the archived predictions. New GPU trajectories were outside this verification.

## Transfer comparators

`extract_embeddings.py` regenerates the frozen initial-structure descriptors using the same ORB-MPA and MACE-MPA-0 checkpoints. Atomwise descriptors are pooled by their per-channel means and standard deviations. Study inputs already contain those arrays.

`fit_fixed_split.py` fits the non-ALIGNN comparators in Table B.1A. It requires pymatgen, scikit-learn and XGBoost in addition to the CPU analysis environment. Split names in the command correspond to the keys in `cohorts/fixed_splits.json`.

`fit_alignn.py` fits the initial-geometry comparator for 300 or 1,000 labels using the fixed-step protocol. With `--orb-relaxed`, it fits the 300-label geometry ablation using ORB-relaxed cells and positions with the archived validation split rule. This script requires PyTorch, JARVIS-Tools and an ALIGNN version with the pure PyTorch graph builder. Its output records the same test IDs and formation-energy units as the archived predictions.

```sh
python scripts/fit_fixed_split.py random 0 --out scratch/fixed_random_draw0.npz
python scripts/fit_alignn.py random 300 0 --orb-relaxed --out scratch/alignn_relaxed_draw0.npz
```
