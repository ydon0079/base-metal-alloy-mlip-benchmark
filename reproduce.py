"""Recompute the numerical results and figures from the archived benchmark."""

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="extracted study data")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "outputs", help="directory for regenerated results"
    )
    parser.add_argument(
        "--refit-grouped", action="store_true", help="refit the grouped transfer models"
    )
    args = parser.parse_args()
    data_dir, output_dir = args.data.resolve(), args.out.resolve()
    if not (data_dir / "structures/pool.jsonl").is_file():
        parser.error(f"Study data not found in {data_dir}. Extract the data archive first.")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    import common_panel
    import orb_controls
    import plot_results
    import pool_results
    import screening_and_relaxation
    import transfer_results
    from grouped_validation import fit_grouped
    from study_data import write_json

    metrics = output_dir / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    grouped_dir = data_dir / "transfer/grouped"
    if args.refit_grouped:
        grouped_dir = output_dir / "grouped_predictions"
        grouped_dir.mkdir(parents=True, exist_ok=True)
        for mode in transfer_results.GROUPED_MODES:
            fit_grouped(data_dir, mode, grouped_dir)
    grouped = transfer_results.grouped_split_metrics(grouped_dir)
    print("Comparing checkpoints and relaxation protocols", flush=True)
    comparison = common_panel.analyse(data_dir)
    orb = orb_controls.analyse(data_dir)
    analyses = screening_and_relaxation.analyse(data_dir, grouped, grouped_dir)
    results = {
        "common_panel": comparison,
        "orb_controls": orb,
        "screening_and_relaxation": analyses,
        "full_pool": pool_results.analyse(data_dir),
        "fixed_transfer": transfer_results.fixed_split_metrics(data_dir),
        "grouped_transfer": transfer_results.grouped_summary(grouped),
    }
    for name, result in results.items():
        write_json(metrics / f"{name}.json", result)

    figures = output_dir / "figures"
    plot_results.render(data_dir, figures, comparison, orb, analyses)
    shutil.copyfile(
        ROOT / "assets/fig01_benchmark_workflow.pdf", figures / "fig01_benchmark_workflow.pdf"
    )
    print(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()
