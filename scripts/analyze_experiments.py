
from pathlib import Path
import hashlib
import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]

STRATEGIES = [
    "prefilter",
    "postfilter",
    "acorn",
]

FILTER_IDS = [
    "corr_005",
    "corr_025",
    "corr_075",
    "uncorr_005",
    "uncorr_025",
    "uncorr_075",
]

FILTER_LABELS = [
    "C-5%",
    "C-25%",
    "C-75%",
    "U-5%",
    "U-25%",
    "U-75%",
]

STRATEGY_LABELS = {
    "prefilter": "Prefilter",
    "postfilter": "Postfilter",
    "acorn": "ACORN",
}

COLORS = {
    "prefilter": "#64748B",
    "postfilter": "#D97706",
    "acorn": "#0D9488",
}

HATCHES = {
    "prefilter": "//",
    "postfilter": "..",
    "acorn": "",
}

RECALL_THRESHOLDS = [
    0.95,
    0.98,
    0.99,
    1.00,
]

KEY_COLUMNS = [
    "strategy",
    "filter_id",
    "parameter_id",
]


def file_sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def configure_plot_style():

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def load_analysis_inputs(root=ROOT):

    root = Path(root)

    summary_dir = root / "results" / "summaries"

    with (
        summary_dir / "experiment_manifest.json"
    ).open("r", encoding="utf-8") as file:

        manifest = json.load(file)

    frozen_path = (
        root / "configs" / "tuned_parameters.yaml"
    )

    with frozen_path.open(
        "r", encoding="utf-8"
    ) as file:

        frozen = yaml.safe_load(file)

    if frozen["status"] != "frozen":
        raise ValueError("Parameters are not frozen")

    if manifest["split"] != "evaluation":
        raise ValueError("Unexpected experiment split")

    if (
        file_sha256(frozen_path)
        != manifest["provenance"][
            "frozen_parameters_sha256"
        ]
    ):
        raise RuntimeError(
            "Frozen parameter hash mismatch"
        )

    for name, record in manifest["outputs"].items():

        path = root / record["path"]

        if file_sha256(path) != record["sha256"]:
            raise RuntimeError(
                f"Experiment output hash mismatch: {name}"
            )

    summary = pd.read_csv(
        summary_dir / "experiment_summary.csv"
    )

    queries = pd.read_csv(
        summary_dir / "query_level_summary.csv"
    )

    reference = pd.read_csv(
        summary_dir / "workload_selection_reference.csv"
    )

    validate_analysis_inputs(
        summary,
        queries,
        frozen,
        manifest,
    )

    return summary, queries, reference, frozen, manifest


def validate_analysis_inputs(
    summary,
    queries,
    frozen,
    manifest,
):

    expected_pairs = {
        (strategy, filter_id)
        for strategy in STRATEGIES
        for filter_id in FILTER_IDS
    }

    actual_pairs = set(
        summary[
            ["strategy", "filter_id"]
        ].itertuples(index=False, name=None)
    )

    if actual_pairs != expected_pairs:
        raise ValueError(
            "Incomplete configuration coverage"
        )

    if len(summary) != len(expected_pairs):
        raise ValueError(
            "Duplicate configuration summaries"
        )

    if summary.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate configuration keys")

    evaluation_ids = set(
        manifest["evaluation"]["evaluation_query_ids"]
    )

    tuning_ids = set(frozen["tuning_query_ids"])

    if evaluation_ids.intersection(tuning_ids):
        raise ValueError("Query split overlap")

    if set(queries["query_id"]) != evaluation_ids:
        raise ValueError("Incorrect evaluation query IDs")

    query_keys = KEY_COLUMNS + ["query_id"]

    if queries.duplicated(query_keys).any():
        raise ValueError("Duplicate query records")

    expected_query_keys = {
        (
            row.strategy,
            row.filter_id,
            row.parameter_id,
            query_id,
        )
        for row in summary.itertuples()
        for query_id in evaluation_ids
    }

    actual_query_keys = set(
        queries[query_keys].itertuples(
            index=False,
            name=None,
        )
    )

    if actual_query_keys != expected_query_keys:
        raise ValueError("Incomplete query coverage")

    for frame in [summary, queries]:

        recall = frame["mean_recall"].to_numpy()
        latency = frame["mean_latency_ms"].to_numpy()

        if not (
            np.isfinite(recall).all()
            and ((recall >= 0) & (recall <= 1)).all()
        ):
            raise ValueError("Invalid recall values")

        if not (
            np.isfinite(latency).all()
            and (latency > 0).all()
        ):
            raise ValueError("Invalid latency values")

        if set(frame["split"]) != {"evaluation"}:
            raise ValueError("Unexpected data split")

    if not (
        queries["num_repetitions"]
        == manifest["benchmark"]["repetitions"]
    ).all():
        raise ValueError("Incorrect repetition count")

    for row in summary.itertuples():

        expected_id = frozen["configurations"][
            row.strategy
        ][row.filter_id]["parameter_id"]

        if row.parameter_id != expected_id:
            raise ValueError(
                "Frozen parameter ID mismatch"
            )


def select_workload_winners(
    summary,
    target_recall,
):

    if not 0 <= target_recall <= 1:
        raise ValueError("Invalid recall target")

    records = []

    for filter_id in FILTER_IDS:

        candidates = summary[
            summary["filter_id"] == filter_id
        ]

        qualifying = candidates[
            candidates["mean_recall"]
            >= target_recall - 1e-12
        ]

        if qualifying.empty:
            raise ValueError(
                f"No qualifying strategy: {filter_id}"
            )

        ranked = qualifying.sort_values(
            [
                "mean_latency_ms",
                "mean_recall",
                "strategy",
            ],
            ascending=[True, False, True],
        )

        winner = ranked.iloc[0].to_dict()

        winner["target_recall"] = target_recall

        winner["num_qualifying_strategies"] = len(
            qualifying
        )

        winner["selection_type"] = (
            "retrospective_workload_reference"
        )

        records.append(winner)

    return pd.DataFrame(records)


def build_threshold_sensitivity(summary):

    frames = []

    for threshold in RECALL_THRESHOLDS:

        winners = select_workload_winners(
            summary,
            threshold,
        )

        frames.append(winners)

    return pd.concat(
        frames,
        ignore_index=True,
    )


def summarize_threshold_sensitivity(sensitivity):

    records = []

    for threshold, group in sensitivity.groupby(
        "target_recall",
        sort=True,
    ):

        record = {
            "target_recall": threshold,
            "num_workloads": len(group),
            "mean_recall": group["mean_recall"].mean(),
            "mean_latency_ms": (
                group["mean_latency_ms"].mean()
            ),
            "mean_failure_rate": (
                group["failure_rate"].mean()
            ),
        }

        for strategy in STRATEGIES:

            record[f"{strategy}_wins"] = int(
                (group["strategy"] == strategy).sum()
            )

        records.append(record)

    return pd.DataFrame(records)


def build_generalization_table(summary, frozen):

    records = []

    for row in summary.itertuples():

        tuning = frozen["configurations"][
            row.strategy
        ][row.filter_id]

        records.append({
            "strategy": row.strategy,
            "filter_id": row.filter_id,
            "parameter_id": row.parameter_id,

            "tuning_mean_recall": (
                tuning["tuning_mean_recall"]
            ),

            "evaluation_mean_recall": (
                row.mean_recall
            ),

            "recall_change_pp": 100 * (
                row.mean_recall
                - tuning["tuning_mean_recall"]
            ),

            "tuning_mean_latency_ms": (
                tuning["tuning_mean_latency_ms"]
            ),

            "evaluation_mean_latency_ms": (
                row.mean_latency_ms
            ),

            "latency_change_percent": 100 * (
                row.mean_latency_ms
                / tuning["tuning_mean_latency_ms"]
                - 1
            ),

            "tuning_meets_target": (
                tuning["meets_target_recall"]
            ),

            "evaluation_meets_target": (
                row.meets_target_recall
            ),
        })

    return pd.DataFrame(records)


def build_tuning_summary(frozen):

    records = []

    for strategy, filters in frozen[
        "configurations"
    ].items():

        for filter_id, record in filters.items():

            records.append({
                "strategy": strategy,
                "filter_id": filter_id,
                "parameter_id": record["parameter_id"],
                "mean_recall": (
                    record["tuning_mean_recall"]
                ),
                "mean_latency_ms": (
                    record["tuning_mean_latency_ms"]
                ),
                "failure_rate": (
                    record["tuning_failure_rate"]
                ),
            })

    return pd.DataFrame(records)


def build_aggregate_comparison(summary, frozen):

    target = frozen["target_recall"]

    records = []

    def add_policy(name, group, policy_type):

        if (
            len(group) != len(FILTER_IDS)
            or set(group["filter_id"]) != set(FILTER_IDS)
        ):
            raise ValueError(
                f"Incomplete policy coverage: {name}"
            )

        records.append({
            "policy": name,
            "policy_type": policy_type,
            "num_workloads": len(group),

            "mean_recall": (
                group["mean_recall"].mean()
            ),

            "mean_latency_ms": (
                group["mean_latency_ms"].mean()
            ),

            "mean_failure_rate": (
                group["failure_rate"].mean()
            ),

            "min_workload_recall": (
                group["mean_recall"].min()
            ),

            "num_workloads_meeting_target": int(
                (
                    group["mean_recall"]
                    >= target - 1e-12
                ).sum()
            ),
        })

    for strategy in STRATEGIES:

        group = summary[
            summary["strategy"] == strategy
        ]

        add_policy(
            f"Always {STRATEGY_LABELS[strategy]}",
            group,
            "fixed_strategy",
        )

    # Derive this policy using tuning measurements only.
    tuning_summary = build_tuning_summary(frozen)

    tuning_winners = select_workload_winners(
        tuning_summary,
        target,
    )

    # Apply the fixed tuning-derived policy to evaluation.
    tuning_policy_results = summary.merge(
        tuning_winners[KEY_COLUMNS],
        on=KEY_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    add_policy(
        "Tuning-derived rule",
        tuning_policy_results,
        "offline_tuning_policy",
    )

    # Retrospective selection using evaluation outcomes.
    heldout_winners = select_workload_winners(
        summary,
        target,
    )

    add_policy(
        "Held-out reference",
        heldout_winners,
        "retrospective_reference",
    )

    comparison = pd.DataFrame(records)

    prefilter_latency = comparison.loc[
        comparison["policy"] == "Always Prefilter",
        "mean_latency_ms",
    ].iloc[0]

    comparison["speedup_vs_prefilter"] = (
        prefilter_latency
        / comparison["mean_latency_ms"]
    )

    comparison["meets_aggregate_target"] = (
        comparison["mean_recall"] >= target - 1e-12
    )

    comparison["meets_all_workload_targets"] = (
        comparison["num_workloads_meeting_target"]
        == len(FILTER_IDS)
    )

    return comparison, tuning_winners


def build_local_selectivity_analysis(queries):

    records = []

    for strategy in STRATEGIES:

        for filter_id in FILTER_IDS:

            group = queries[
                (queries["strategy"] == strategy)
                & (queries["filter_id"] == filter_id)
            ]

            local = group["local_selectivity_exact"]
            recall = group["mean_recall"]
            latency = group["mean_latency_ms"]

            def safe_correlation(x, y):

                if x.nunique() < 2 or y.nunique() < 2:
                    return np.nan

                return float(x.corr(y))

            records.append({
                "strategy": strategy,
                "filter_id": filter_id,
                "num_queries": len(group),

                "mean_local_selectivity": local.mean(),

                "pearson_local_recall": (
                    safe_correlation(local, recall)
                ),

                "pearson_local_latency": (
                    safe_correlation(local, latency)
                ),

                "num_zero_local_queries": int(
                    (local == 0).sum()
                ),

                "num_zero_recall_queries": int(
                    (recall == 0).sum()
                ),

                "num_perfect_recall_queries": int(
                    (recall == 1).sum()
                ),

                "num_queries_with_failure": int(
                    group["any_failure"].sum()
                ),
            })

    return pd.DataFrame(records)


def save_figure(fig, output_dir, name):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_dir / f"{name}.pdf"
    )

    fig.savefig(
        output_dir / f"{name}.png",
        dpi=300,
    )

    plt.close(fig)


def plot_heldout_recall(
    summary,
    output_dir,
    target_recall,
):

    fig, ax = plt.subplots(
        figsize=(6.8, 2.8)
    )

    x = np.arange(len(FILTER_IDS))
    width = 0.24

    for index, strategy in enumerate(STRATEGIES):

        values = (
            summary[
                summary["strategy"] == strategy
            ]
            .set_index("filter_id")
            .loc[FILTER_IDS, "mean_recall"]
            .to_numpy()
        )

        ax.bar(
            x + (index - 1) * width,
            values * 100,
            width=width,
            label=STRATEGY_LABELS[strategy],
            color=COLORS[strategy],
            hatch=HATCHES[strategy],
            edgecolor="black",
            linewidth=0.4,
        )

    ax.axhline(
        target_recall * 100,
        color="black",
        linestyle="--",
        linewidth=1,
        label=f"{target_recall:.0%} target",
    )

    ax.set_ylabel("Mean Recall@10 (%)")
    ax.set_xticks(x, FILTER_LABELS)
    ax.set_ylim(0, 105)

    ax.grid(
        axis="y",
        alpha=0.2,
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "heldout_recall",
    )


def plot_heldout_latency(summary, output_dir):

    fig, ax = plt.subplots(
        figsize=(6.8, 3.0)
    )

    x = np.arange(len(FILTER_IDS))
    width = 0.24

    for index, strategy in enumerate(STRATEGIES):

        group = (
            summary[
                summary["strategy"] == strategy
            ]
            .set_index("filter_id")
            .loc[FILTER_IDS]
        )

        positions = x + (index - 1) * width

        ax.bar(
            positions,
            group["mean_latency_ms"],
            width=width,
            label=STRATEGY_LABELS[strategy],
            color=COLORS[strategy],
            hatch=HATCHES[strategy],
            edgecolor="black",
            linewidth=0.4,
        )

        ax.scatter(
            positions,
            group["p95_latency_ms"],
            marker="_",
            s=65,
            color="black",
            zorder=4,
            label="P95" if index == 0 else None,
        )

    ax.set_yscale("log")
    ax.set_ylim(0.02, 30)

    ax.set_ylabel("Search latency (ms)")
    ax.set_xticks(x, FILTER_LABELS)

    ax.grid(
        axis="y",
        which="major",
        alpha=0.2,
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "heldout_latency",
    )


def plot_recall_latency_tradeoff(
    comparison,
    output_dir,
    target_recall,
):

    fig, ax = plt.subplots(
        figsize=(3.5, 3.2)
    )

    styles = {
        "Always Prefilter": (
            COLORS["prefilter"], "o"
        ),
        "Always Postfilter": (
            COLORS["postfilter"], "s"
        ),
        "Always ACORN": (
            COLORS["acorn"], "^"
        ),
        "Tuning-derived rule": (
            "#2563EB", "D"
        ),
        "Held-out reference": (
            "#7C3AED", "X"
        ),
    }

    for row in comparison.itertuples():

        color, marker = styles[row.policy]

        ax.scatter(
            row.mean_latency_ms,
            row.mean_recall * 100,
            color=color,
            marker=marker,
            s=48,
            label=row.policy,
            edgecolor="black",
            linewidth=0.4,
            zorder=3,
        )

    ax.axhline(
        target_recall * 100,
        linestyle="--",
        color="black",
        linewidth=0.8,
    )

    ax.set_xscale("log")

    ax.set_xlabel("Mean search latency (ms)")
    ax.set_ylabel("Mean Recall@10 (%)")

    ax.set_ylim(85, 102)

    ax.grid(alpha=0.2)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        ncol=2,
        fontsize=7,
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "recall_latency_tradeoff",
    )


def plot_strategy_selection(
    winners,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(3.5, 2.1)
    )

    matrix = np.empty(
        (2, 3),
        dtype=int,
    )

    lookup = winners.set_index("filter_id")

    for index, filter_id in enumerate(FILTER_IDS):

        strategy = lookup.loc[
            filter_id,
            "strategy",
        ]

        row, col = divmod(index, 3)

        matrix[row, col] = STRATEGIES.index(
            strategy
        )

    cmap = ListedColormap([
        COLORS[strategy]
        for strategy in STRATEGIES
    ])

    ax.imshow(
        matrix,
        cmap=cmap,
        vmin=-0.5,
        vmax=2.5,
        aspect="auto",
    )

    ax.set_xticks(
        [0, 1, 2],
        ["5%", "25%", "75%"],
    )

    ax.set_yticks(
        [0, 1],
        ["Correlated", "Uncorrelated"],
    )

    ax.set_xlabel("Global selectivity")

    for row in range(2):

        for col in range(3):

            strategy = STRATEGIES[
                matrix[row, col]
            ]

            ax.text(
                col,
                row,
                STRATEGY_LABELS[strategy],
                ha="center",
                va="center",
                color="white",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xticks(
        np.arange(-0.5, 3, 1),
        minor=True,
    )

    ax.set_yticks(
        np.arange(-0.5, 2, 1),
        minor=True,
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=2,
    )

    ax.tick_params(
        which="both",
        length=0,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "strategy_selection",
    )


def plot_threshold_sensitivity(
    threshold_summary,
    output_dir,
):

    fig, ax = plt.subplots(
        figsize=(3.5, 2.6)
    )

    x = np.arange(len(threshold_summary))
    bottom = np.zeros(len(threshold_summary))

    for strategy in STRATEGIES:

        values = threshold_summary[
            f"{strategy}_wins"
        ].to_numpy()

        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.65,
            color=COLORS[strategy],
            hatch=HATCHES[strategy],
            edgecolor="black",
            linewidth=0.4,
            label=STRATEGY_LABELS[strategy],
        )

        for index, value in enumerate(values):

            if value > 0:

                ax.text(
                    index,
                    bottom[index] + value / 2,
                    str(int(value)),
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                )

        bottom += values

    ax.set_xticks(
        x,
        [
            f"{value:.0%}"
            for value in threshold_summary[
                "target_recall"
            ]
        ],
    )

    ax.set_xlabel("Required mean Recall@10")
    ax.set_ylabel("Workloads won")

    ax.set_yticks(
        range(len(FILTER_IDS) + 1)
    )

    ax.set_ylim(
        0,
        len(FILTER_IDS) + 0.3,
    )

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "recall_threshold_sensitivity",
    )


def plot_local_selectivity_analysis(
    queries,
    output_dir,
    target_recall,
):

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(6.8, 4.2),
        sharex=True,
        sharey=True,
    )

    for index, filter_id in enumerate(FILTER_IDS):

        row, col = divmod(index, 3)

        ax = axes[row, col]

        for strategy, marker in [
            ("postfilter", "s"),
            ("acorn", "o"),
        ]:

            group = queries[
                (queries["strategy"] == strategy)
                & (queries["filter_id"] == filter_id)
            ]

            # Aggregate overlapping observations.
            points = (
                group.groupby(
                    [
                        "local_selectivity_exact",
                        "mean_recall",
                    ]
                )
                .size()
                .reset_index(name="count")
            )

            ax.scatter(
                points["local_selectivity_exact"] * 100,
                points["mean_recall"] * 100,
                s=10 + 5 * np.sqrt(points["count"]),
                color=COLORS[strategy],
                marker=marker,
                alpha=0.55,
                edgecolors="none",
            )

        ax.axhline(
            target_recall * 100,
            color="black",
            linestyle="--",
            linewidth=0.6,
        )

        ax.set_title(FILTER_LABELS[index])
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.grid(alpha=0.15)

    fig.supxlabel(
        "Exact local selectivity (%)",
        fontsize=9,
    )

    fig.supylabel(
        "Query-level Recall@10 (%)",
        fontsize=9,
    )

    handles = [
        Patch(
            facecolor=COLORS[strategy],
            label=STRATEGY_LABELS[strategy],
        )
        for strategy in ["postfilter", "acorn"]
    ]

    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
    )

    fig.tight_layout(
        rect=[0.02, 0.02, 1, 0.91]
    )

    save_figure(
        fig,
        output_dir,
        "local_selectivity_analysis",
    )


def main():

    configure_plot_style()

    (
        summary,
        queries,
        reference,
        frozen,
        manifest,
    ) = load_analysis_inputs()

    summary_dir = (
        ROOT / "results" / "summaries" / "analysis"
    )

    figure_dir = (
        ROOT / "results" / "figures"
    )

    target = frozen["target_recall"]

    print("Experimental inputs validated.")

    winners = select_workload_winners(
        summary,
        target,
    )

    # Independently verify the original workload reference.
    expected = (
        reference[KEY_COLUMNS]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    actual = (
        winners[KEY_COLUMNS]
        .sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        expected,
        actual,
    )

    sensitivity = build_threshold_sensitivity(
        summary
    )

    threshold_summary = (
        summarize_threshold_sensitivity(
            sensitivity
        )
    )

    generalization = build_generalization_table(
        summary,
        frozen,
    )

    comparison, tuning_winners = (
        build_aggregate_comparison(
            summary,
            frozen,
        )
    )

    local_analysis = (
        build_local_selectivity_analysis(
            queries
        )
    )

    tables = {
        "recall_threshold_winners.csv": sensitivity,

        "recall_threshold_summary.csv": (
            threshold_summary
        ),

        "tuning_evaluation_comparison.csv": (
            generalization
        ),

        "aggregate_strategy_comparison.csv": (
            comparison
        ),

        "tuning_workload_rule.csv": (
            tuning_winners
        ),

        "local_selectivity_analysis.csv": (
            local_analysis
        ),
    }

    summary_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for filename, table in tables.items():

        path = summary_dir / filename

        table.to_csv(
            path,
            index=False,
        )

        print(f"Saved: {path}")

    plot_heldout_recall(
        summary,
        figure_dir,
        target,
    )

    plot_heldout_latency(
        summary,
        figure_dir,
    )

    plot_recall_latency_tradeoff(
        comparison,
        figure_dir,
        target,
    )

    plot_strategy_selection(
        winners,
        figure_dir,
    )

    plot_threshold_sensitivity(
        threshold_summary,
        figure_dir,
    )

    plot_local_selectivity_analysis(
        queries,
        figure_dir,
        target,
    )

    print("\nAggregate strategy comparison:")

    print(
        comparison[[
            "policy",
            "mean_recall",
            "mean_latency_ms",
            "mean_failure_rate",
            "speedup_vs_prefilter",
            "num_workloads_meeting_target",
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\nRecall threshold sensitivity:")

    print(
        threshold_summary
        .round(4)
        .to_string(index=False)
    )

    print("\nTuning-derived workload rule:")

    print(
        tuning_winners[[
            "filter_id",
            "strategy",
            "parameter_id",
        ]].to_string(index=False)
    )

    print("\nAnalysis complete.")
    print(f"Analysis tables: {len(tables)}")
    print("Figures generated: 6")
    print("Figure formats: PDF and PNG")
    print("New searches executed: 0")
    print("Frozen parameters modified: False")


if __name__ == "__main__":
    main()
