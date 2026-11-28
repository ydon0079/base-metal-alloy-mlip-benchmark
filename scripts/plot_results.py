"""Render the manuscript's four quantitative figures."""

import matplotlib
import numpy as np

from metrics import GAP_LABELS, composition_key, load_stage, pair_correct
from study_data import jsonl, prediction_file, read_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

BASE_COLORS = {
    "EquiformerV3": "#007a60",
    "ORB": "#006cab",
    "MACE": "#c45719",
    "CHGNet": "#75649c",
}


MM_PER_INCH = 25.4
FULL_WIDTH_MM = 173.8
MODELS = ("EquiformerV3", "ORB", "ORB-OMAT", "MACE", "CHGNet")
LABELS = {model: "ORB-MPA" if model == "ORB" else model for model in MODELS}
COLORS = {**BASE_COLORS, "ORB-OMAT": "#273e71"}
REFERENCE = "#626c75"
GRID = "#e4e7e9"
MARKERS = dict(zip(MODELS, ("o", "s", "P", "^", "D")))
LINESTYLES = dict(zip(MODELS, ("-", "--", (0, (5, 1.4, 1.2, 1.4, 1.2, 1.4)), "-.", ":")))

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8,
    "mathtext.fontset": "dejavusans",
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "axes.axisbelow": True,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "lines.linewidth": 1.3,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "pdf.use14corefonts": False,
}


def figure_size(height_mm):
    return FULL_WIDTH_MM / MM_PER_INCH, height_mm / MM_PER_INCH


def merge_checkpoint_results(report, followup):
    coverage = report["coverage"]
    omat = followup["orb_omat"]
    if (
        set(followup["models"]) != set(MODELS)
        or followup["panel_n"] != coverage["panel_n"]
        or followup["bcc_fcc_pair_n"] != coverage["pair_n"]
        or omat["threshold_48"]["n"] != coverage["threshold_n"]
    ):
        raise ValueError("ORB follow-up and original report cover different evaluation panels")

    for name, key in (("all", "screening_all"), ("sqs_5plus", "screening_sqs_5plus")):
        baseline = report["screening"][name]["ORB"]
        scores = omat[key]
        if any(scores[field] != baseline[field] for field in ("n", "truth_size")):
            raise ValueError(f"The two ORB checkpoints used different screening targets for {name}")
        report["screening"][name]["ORB-OMAT"] = scores

    report["bcc_fcc"]["ORB-OMAT"] = omat["bcc_fcc"]
    report["threshold_48"]["ORB-OMAT"] = {
        "n": omat["threshold_48"]["n"],
        "fixed_reference_delta_mae_mev": omat["threshold_48"]["delta_mae_ci_mev"],
    }
    return report


def model_legend(lines=False):
    handles = []
    for model in MODELS:
        handles.append(
            Line2D(
                [],
                [],
                color=COLORS[model],
                marker=MARKERS[model],
                markersize=4,
                linestyle=LINESTYLES[model] if lines else "none",
                label=LABELS[model],
            )
        )
    return handles


def plot_screening(report, revision=None):
    fig = plt.figure(figsize=figure_size(86 if revision else 75), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.18 if revision else 0.09))
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1], sharey=left)
    panels = (
        (left, "sqs_5plus", "a   SQS with ≥5 elements", 280, 1.0),
        (right, "all", "b   Full evaluation panel", 400, 0.95),
    )
    for ax, cohort, title, max_budget, target in panels:
        scores = report["screening"][cohort]
        reference = scores[MODELS[0]]
        for model in MODELS:
            score = scores[model]
            curve = np.r_[0, score["curve_to_400"][:max_budget]]
            budget = score["min_budget"][str(target)]
            if budget > max_budget or curve[budget - 1] >= target or curve[budget] < target:
                raise ValueError(f"Inconsistent screening budget for {cohort}, {model}")
            ax.step(
                np.arange(len(curve)),
                curve,
                where="post",
                color=COLORS[model],
                linestyle=LINESTYLES[model],
                zorder=3,
            )
            ax.plot(
                budget,
                curve[budget],
                marker=MARKERS[model],
                color=COLORS[model],
                markersize=4,
                zorder=4,
            )

        if revision and cohort == "sqs_5plus":
            comparisons = revision["screening"]
            k = np.arange(max_budget + 1)
            initial = comparisons["high_component"]["ORB-MPA initial"]["curve_to_400"]
            ax.step(
                k,
                np.r_[0, initial[:max_budget]],
                where="post",
                color="#427b9a",
                linestyle=(0, (1, 2)),
                linewidth=1.5,
                zorder=3,
            )
            ridge = np.array(
                [
                    np.r_[0, row["curve_to_400"][:max_budget]]
                    for row in comparisons["ridge_reduced_composition_300"]
                ]
            )
            ax.fill_between(
                k,
                ridge.min(axis=0),
                ridge.max(axis=0),
                step="post",
                color="#8e483d",
                alpha=0.16,
                linewidth=0,
                zorder=2,
            )
            ax.step(
                k,
                ridge.mean(axis=0),
                where="post",
                color="#8e483d",
                linestyle=(0, (7, 2)),
                linewidth=1.25,
                zorder=3,
            )
            for budget in (50, 75, 100):
                ax.axvline(budget, color=GRID, linewidth=0.55, zorder=0)

        ax.plot(
            [0, max_budget],
            [0, max_budget / reference["n"]],
            color=REFERENCE,
            linewidth=0.9,
            linestyle=(0, (1, 2)),
        )
        ax.axhline(target, color=REFERENCE, linewidth=0.65, linestyle="--", alpha=0.55)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color=GRID, linewidth=0.55)
        ax.set(
            xlim=(0, max_budget),
            ylim=(0, 1.055),
            yticks=(0, 0.25, 0.5, 0.75, 1),
            xlabel="Candidates selected for DFT review",
            ylabel=f"Recall of DFT lowest {reference['truth_size']}",
            title=f"{title}  ($n$ = {reference['n']:,})",
        )
        if revision and cohort == "sqs_5plus":
            continue
        ax.text(
            0.97,
            0.52,
            f"Candidates for {target:.0%} recall",
            transform=ax.transAxes,
            ha="right",
            va="center",
            color=REFERENCE,
        )
        for x, model in zip(np.linspace(0.37, 0.89, len(MODELS)), MODELS):
            budget = scores[model]["min_budget"][str(target)]
            ax.plot(
                x,
                0.44,
                marker=MARKERS[model],
                color=COLORS[model],
                markersize=3.5,
                transform=ax.transAxes,
            )
            ax.annotate(
                str(budget),
                (x, 0.44),
                xycoords="axes fraction",
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontweight="bold",
            )

    legend = fig.add_subplot(grid[1, :])
    legend.axis("off")
    handles = model_legend(lines=True)
    handles.append(
        Line2D(
            [],
            [],
            label="Random expectation",
            color=REFERENCE,
            linewidth=0.9,
            linestyle=(0, (1, 2)),
        )
    )
    if revision:
        handles.extend(
            (
                Line2D(
                    [],
                    [],
                    label="ORB-MPA initial",
                    color="#427b9a",
                    linestyle=(0, (1, 2)),
                    linewidth=1.5,
                ),
                Line2D(
                    [],
                    [],
                    label="Composition ridge (300 labels)",
                    color="#8e483d",
                    linestyle=(0, (7, 2)),
                    linewidth=1.25,
                ),
            )
        )
    legend.legend(
        handles=handles,
        loc="center",
        ncols=4 if revision else len(handles),
        handlelength=1.7,
        handletextpad=0.5,
        columnspacing=1.25,
    )
    return fig


def signed_pair_gaps(data_dir, report):
    manifest = read_json(data_dir / "cohorts/common_panel.json")
    pairs = manifest["bcc_fcc_pairs"]
    ids = {ident for pair in pairs for ident in pair}
    rows = {row["id"]: row for row in jsonl(data_dir / "structures/pool.jsonl") if row["id"] in ids}
    for bcc, fcc in pairs:
        a, b = rows[bcc], rows[fcc]
        if (a["lattice"], b["lattice"]) != ("bcc", "fcc") or composition_key(a) != composition_key(
            b
        ):
            raise ValueError(f"Invalid BCC/FCC pair: {bcc}, {fcc}")

    dft = np.array([rows[fcc]["ef_dft"] - rows[bcc]["ef_dft"] for bcc, fcc in pairs]) * 1000
    signed = dft != 0
    gaps = {}
    for model, name in (("EquiformerV3", "eqv3_oam_f005"), ("ORB-OMAT", "orb_omat_f005")):
        stage = load_stage(prediction_file(data_dir, name), ids)
        # The elemental reference term cancels within a same-composition pair.
        pred = np.array([stage[fcc]["e_pa"] - stage[bcc]["e_pa"] for bcc, fcc in pairs]) * 1000
        result = report["bcc_fcc"][model]["overall"]
        if signed.sum() != result["n"] or not np.isclose(
            pair_correct(dft[signed], pred[signed]).mean(), result["accuracy"][0]
        ):
            raise ValueError(f"Pair data disagree with the summary for {model}")
        gaps[model] = pred[signed]
    return dft[signed], gaps


def plot_ordering(data_dir, report):
    fig = plt.figure(figsize=figure_size(123), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=(1, 0.07, 1.38))
    ax = fig.add_subplot(grid[0, :])
    x = np.arange(len(GAP_LABELS))
    baseline = [report["bcc_fcc"][MODELS[0]]["bins"][key] for key in GAP_LABELS]
    for index, model in enumerate(MODELS):
        bins = report["bcc_fcc"][model]["bins"]
        estimate, low, high = np.array([bins[key]["accuracy"] for key in GAP_LABELS]).T
        offset = (index - (len(MODELS) - 1) / 2) * 0.13
        ax.errorbar(
            x + offset,
            estimate,
            yerr=(estimate - low, high - estimate),
            fmt=MARKERS[model],
            color=COLORS[model],
            markersize=4.4,
            elinewidth=0.9,
            capsize=2.2,
            capthick=0.8,
        )

    for index, entry in enumerate(baseline):
        ax.hlines(
            entry["majority_accuracy"],
            index - 0.34,
            index + 0.34,
            color=REFERENCE,
            linewidth=1,
            linestyle="--",
            zorder=1,
        )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color=GRID, linewidth=0.55)
    ax.set(
        xlim=(-0.5, len(x) - 0.5),
        ylim=(0.33, 1.025),
        yticks=(0.4, 0.6, 0.8, 1),
        xticks=x,
        xticklabels=[f"{key}\n($n$ = {entry['n']})" for key, entry in zip(GAP_LABELS, baseline)],
        xlabel="Absolute DFT energy gap (meV/atom)",
        ylabel="Correct ordering",
        title="a   Same-composition BCC/FCC ranking",
    )

    legend = fig.add_subplot(grid[1, :])
    legend.axis("off")
    handles = model_legend()
    handles.append(Line2D([], [], color=REFERENCE, linestyle="--", label="DFT majority class"))
    legend.legend(
        handles=handles,
        loc="center",
        ncols=len(handles),
        handlelength=1.7,
        handletextpad=0.5,
        columnspacing=1.25,
    )

    dft, gaps = signed_pair_gaps(data_dir, report)
    max_gap = max(np.max(np.abs(series)) for series in (dft, *gaps.values()))
    limit = 10 * (np.floor(max_gap / 10) + 1)
    for index, (model, pred) in enumerate(gaps.items()):
        scatter = fig.add_subplot(grid[2, index])
        for xy in ((-limit, 0), (0, -limit)):
            scatter.add_patch(Rectangle(xy, limit, limit, facecolor="#f6e9e6", edgecolor="none"))
        scatter.axhline(0, color=REFERENCE, linewidth=0.7)
        scatter.axvline(0, color=REFERENCE, linewidth=0.7)
        scatter.plot(
            [-limit, limit], [-limit, limit], color=REFERENCE, linewidth=0.8, linestyle="--"
        )
        scatter.scatter(
            dft,
            pred,
            color=COLORS[model],
            s=9,
            alpha=0.62,
            edgecolors="none",
            marker=MARKERS[model],
            zorder=3,
        )
        scatter.text(
            0.04,
            0.96,
            "Opposite ordering",
            transform=scatter.transAxes,
            ha="left",
            va="top",
            color="#754b43",
            fontsize=7.5,
        )
        scatter.set(
            xlim=(-limit, limit),
            ylim=(-limit, limit),
            xticks=(-80, -40, 0, 40, 80),
            yticks=(-80, -40, 0, 40, 80),
            xlabel=r"DFT $E_{\mathrm{FCC}}-E_{\mathrm{BCC}}$ (meV/atom)",
            ylabel="Predicted gap (meV/atom)",
            title=f"{('b', 'c')[index]}   {LABELS[model]}",
            aspect="equal",
        )
    return fig


def plot_relaxation(report, revision):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=figure_size(69), layout="constrained", gridspec_kw={"width_ratios": (1, 1.04)}
    )
    means = revision["convergence"]["all_mae"]
    interaction = revision["convergence"]["interaction"]
    n = revision["convergence"]["n"]
    color = COLORS["ORB"]
    left.plot([0, 1], means[:2], "o-", color=color, markersize=4.5, label="Full cell")
    left.plot(
        [0, 1],
        means[2:],
        "s--",
        color=color,
        markersize=4.5,
        markerfacecolor="white",
        label="Fixed shape",
    )
    left.set(
        xlim=(-0.15, 1.15),
        ylim=(22.7, 34.5),
        yticks=(24, 26, 28, 30, 32, 34),
        xticks=(0, 1),
        xticklabels=("0.05", "0.01"),
        xlabel="Force threshold (eV/Å)",
        ylabel="Formation energy MAE (meV/atom)",
        title=f"a   ORB-MPA constraint comparison ($n$ = {n:,})",
    )
    left.grid(axis="y", color=GRID, linewidth=0.55)
    left.legend(loc="upper left", ncols=2, borderaxespad=0.35, columnspacing=0.9)
    left.annotate(
        f"{means[1] - means[0]:+.2f}",
        (1.02, means[1]),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        color=color,
    )
    left.annotate(
        f"{means[3] - means[2]:+.2f}",
        (1.02, means[3]),
        xytext=(0, -5),
        textcoords="offset points",
        ha="right",
        va="top",
        color=color,
    )
    effect, low, high = interaction
    left.text(
        0.5,
        0.045,
        f"Interaction {effect:+.2f} meV/atom\n95% CI [{low:.2f}, {high:.2f}]",
        transform=left.transAxes,
        ha="center",
        va="bottom",
        fontsize=8,
    )

    threshold = report["threshold_48"]
    models = [model for model in MODELS if model in threshold]
    for y, model in enumerate(models):
        estimate, lo, hi = threshold[model]["fixed_reference_delta_mae_mev"]
        right.errorbar(
            estimate,
            y,
            xerr=[[estimate - lo], [hi - estimate]],
            color=COLORS[model],
            fmt=MARKERS[model],
            markersize=4.8,
            elinewidth=1.1,
            capsize=3,
            zorder=3,
        )
        right.annotate(
            f"{estimate:+.2f}",
            (estimate, y),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            color=COLORS[model],
        )

    right.axvline(0, color=REFERENCE, linewidth=0.85, linestyle="--")
    right.grid(axis="x", color=GRID, linewidth=0.55)
    right.set(
        xlim=(-0.55, 9),
        ylim=(len(models) - 0.5, -0.5),
        xticks=(0, 2, 4, 6, 8),
        yticks=np.arange(len(models)),
        yticklabels=[LABELS[model] for model in models],
        xlabel="MAE at 0.01 − MAE at 0.05 (meV/atom)",
        title=f"b   Full-cell comparison ($n$ = {threshold[models[0]]['n']})",
    )
    return fig


def plot_gap_review(revision):
    """Plot budget and error when DFT resolves the smallest predicted gaps."""
    fig, (left, right) = plt.subplots(1, 2, figsize=figure_size(56), layout="constrained")
    curve = revision["pairs"]["risk_curve"]["ORB-OMAT"]
    reviewed = np.arange(246)
    color = COLORS["ORB-OMAT"]
    points = [0, 33, 82, 164]
    for ax, metric, ylabel, title in (
        (left, "wrong_rate", "Wrong single selections", "a   Ordering error"),
        (right, "regret", "DFT energy regret (meV/atom)", "b   Mean selection regret"),
    ):
        values = np.array(curve[metric])[: len(reviewed)]
        ax.plot(reviewed, values, color=color)
        ax.plot(points, values[points], "o", color=color, markersize=4)
        ax.axvline(82, color=REFERENCE, linestyle=":", linewidth=0.75)
        ax.set(
            xlim=(0, len(reviewed) - 1), xlabel="Additional DFT reviews", ylabel=ylabel, title=title
        )
        ax.grid(axis="y", color=GRID, linewidth=0.55)
    left.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return fig


def render(data_dir, output_dir, report, orb, analyses):
    report = merge_checkpoint_results(report, orb)
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figures = {
            "fig02_dft_review_budget": plot_screening(report, analyses),
            "fig03_bcc_fcc_ordering": plot_ordering(data_dir, report),
            "fig04_relaxation_protocol": plot_relaxation(report, analyses),
            "figC1_predicted_gap_review": plot_gap_review(analyses),
        }
        for name, figure in figures.items():
            figure.savefig(output_dir / f"{name}.pdf")
            figure.savefig(output_dir / f"{name}.png", dpi=300)
            plt.close(figure)
