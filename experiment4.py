import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import matplotlib.pyplot as plt

import project
import experiment2 as exp2

W_VALUES = [0.0, 0.25, 0.5, 0.75, 1.0]
LAMBDA_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SHARPNESS_WEIGHT = 0.7
FOLD_THRESHOLDS = {0: 20, 1: 18, 2: 18, 3: 18, 4: 18} 
RESULTS_PATH = Path("results/exp4_results.json")
FIGURE_PATH = Path("figures/experiment4.png")
METRICS = ["precision", "recall", "f1", "photos_kept", "saved_fraction_photos", "saved_fraction_size", "mb_saved"]
BASELINES = ["keep-all", "sharpest-only", "random"]


def run_fold(fold: int, groups: dict, folds: dict, hashes: dict, features: dict, is_keep: dict, size_of: dict, threshold: int) -> dict:
    """
    Run combinations of w and lam on one fold's test images and measure the baselines

    Args:
        fold: the fold containing the test set
        groups: dict mapping group ID -> filenames (ground-truth)
        folds: dict mapping group ID -> fold number
        hashes: dict mapping filename -> pHash
        features: dict mapping filename -> its sharpness/exposure scores
        is_keep: dict mapping filename -> boolean (True if labeled as keep)
        size_of: dict mapping filename -> file size in bytes
        threshold: this fold's Experiment 1 threshold; also the diversity scale

    Returns:
        dict with "fold", "threshold", "n_test_photos", "points" and "baselines" 
    """
    _, test_names = project.get_fold_names(groups, folds, fold)
    test_groups = exp2.predicted_groups(test_names, hashes, threshold)
    quality = project.quality_scores(features, {i: g for i, g in enumerate(test_groups)}, SHARPNESS_WEIGHT)

    # evaluate all combinations of w and lam for quality-diversity method
    points = []
    for w, lam in product(W_VALUES, LAMBDA_VALUES):
        kept = exp2.select_in_groups(test_groups, quality, hashes, w, lam, threshold)
        points.append(dict(exp2.evaluate_keep(kept, test_names, is_keep, size_of), w=w, lam=lam))

    # evaluate random method over 20 draws
    draws = []
    for kept in exp2.random_draws(test_groups, seed=exp2.RANDOM_SEED):
        draws.append(exp2.evaluate_keep(kept, test_names, is_keep, size_of))

    # evaluate the baseline methods
    baselines = {
        "keep-all": exp2.evaluate_keep(exp2.keep_all(test_groups), test_names, is_keep, size_of),
        "sharpest-only": exp2.evaluate_keep(exp2.keep_sharpest(test_groups, features), test_names, is_keep, size_of),
        "random": {metric: mean(d[metric] for d in draws) for metric in draws[0]},
    }

    return {"fold": fold, "threshold": threshold, "n_test_photos": len(test_names), "points": points, "baselines": baselines}


def run_experiment4(groups: dict, folds: dict, hashes: dict, features: dict, is_keep: dict, size_of: dict, fold_thresholds: dict) -> list:
    n_folds = max(folds.values()) + 1

    result = []
    for fold in range(n_folds):
        result.append(run_fold(fold, groups, folds, hashes, features, is_keep, size_of, fold_thresholds[fold]))
        
    return result


def _calculate_metrics(values: list) -> dict:
    """
    Calculate mean and sample standard deviation (0.0 when there is only one value)

    Args:
        values: a list containing values to aggregrate
    
    Returns:
        a dict containing the metrics {"mean", "std"}
    """
    return {"mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0}


def summarize(fold_records: list) -> dict:
    """
    Mean and standard deviation over folds of every metric, for every (w, lam) and every baseline

    Args:
        fold_records: a list containing the results (dicts) for each fold

    Returns:
        a dict containing {"points": [{"w", "lam", <metric>: {"mean", "std"}, ...}], "baselines": {name: {<metric>: {"mean", "std"}}}}
    """
    points = []
    for w, lam in product(W_VALUES, LAMBDA_VALUES):
        rows = []
        for record in fold_records:
            for point in record["points"]:
                if point["w"] == w and point["lam"] == lam:
                    rows.append(point)

        point = {"w": w, "lam": lam}
        point.update({metric: _calculate_metrics([row[metric] for row in rows]) for metric in METRICS})
        points.append(point)

    baselines = {name: {metric: _calculate_metrics([r["baselines"][name][metric] for r in fold_records])
                        for metric in METRICS} for name in BASELINES}
    
    return {"points": points, "baselines": baselines}

def plot_experiment4(summary: dict, out_path: Path) -> None:
    """
    Save a two-panel figure of keep F1 against storage saved 

    Args:
        summary: a dict that contains results and metrics for all selection methods
        out_path: Path to save the experiment figure
    """
    # setting some variables ahead of time
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    storage_metrics = [("saved_fraction_photos", "Share of photos saved"), ("saved_fraction_size", "Share of file size saved")]
    colors = plt.cm.viridis([i / max(1, len(W_VALUES) - 1) for i in range(len(W_VALUES))])
    base_style = {"keep-all": ("s", "black"), "sharpest-only": ("*", "red"), "random": ("^", "gray")}   # for the 3 baselines
    keep_all, sharpest = summary["baselines"]["keep-all"], summary["baselines"]["sharpest-only"]    # used later to pot the keep-sharpest line

    for panel, (ax, (metric, label)) in enumerate(zip(axes, storage_metrics)):
        # plot the keep-all to sharpest-only line (black --)
        ax.plot([keep_all[metric]["mean"], sharpest[metric]["mean"]],
                [keep_all["f1"]["mean"], sharpest["f1"]["mean"]],
                linestyle="--", color="black", linewidth=1.2, zorder=1,
                label="keep-all to sharpest-only line" if panel == 0 else None)

        # plot a coloured line for each w value
        # each point along the lines represent a lam value
        for color, w in zip(colors, W_VALUES):
            line = sorted((p for p in summary["points"] if p["w"] == w), key=lambda p: p["lam"])
            ax.plot([p[metric]["mean"] for p in line], [p["f1"]["mean"] for p in line],
                    marker="o", markersize=4, color=color, label=f"w = {w}" if panel == 0 else None)

        # plot the baseline points
        for name, (marker, color) in base_style.items():
            b = summary["baselines"][name]
            ax.scatter(b[metric]["mean"], b["f1"]["mean"], marker=marker, color=color, s=130,
                       edgecolor="black", zorder=5, label=name if panel == 0 else None)
            
        ax.set_xlabel(label)
        ax.set_ylabel("Mean Keep F1")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        ax.grid(alpha=0.3)

    # construct the legend underneath the plot
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def main():
    paths = project.get_images(project.RAW_DIR)
    hashes = project.compute_hashes(paths)
    features = project.compute_features(paths)
    groups, _, is_keep = project.load_labels()
    folds = project.load_folds(groups)
    size_of = exp2.file_sizes(paths)

    fold_records = run_experiment4(groups, folds, hashes, features, is_keep, size_of, FOLD_THRESHOLDS)
    summary = summarize(fold_records)
    plot_experiment4(summary, FIGURE_PATH)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump({"settings": {"sharpness_w": SHARPNESS_WEIGHT, "w_values": W_VALUES, "lambda_values": LAMBDA_VALUES},
                   "folds": fold_records, "summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()