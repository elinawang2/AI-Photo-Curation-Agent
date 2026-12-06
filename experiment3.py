import json
import time
from itertools import combinations, product
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt

import project
import experiment2 as exp2

MATCH_TOLERANCE = 1e-9
N_WORST_SHOWN = 5


def exhaustive_best_subset(names: list, quality: dict, hashes: dict, w: float, lam: float, distance_scale: float) -> list:
    """
    Find the subset of the group with the highest objective value using exhaustive selection (trying every subset)
    Ties keep the first subset found (fewest photos first, then alphabetical)

    Args:
        names: list of filenames in one group
        quality: dict mapping filename to quality score
        hashes: dict mapping filename to pHash
        w: a float containing the diversity weight in [0, 1]
        lam: float containing cost of keeping one more photo
        distance_scale: a float containing the amount to scale distances by

    Returns:
        a list containing the best subset as a sorted list of filenames
    """
    names = sorted(names)

    diversity = project.calculate_pairwise_diversity(names, hashes, distance_scale)
    best_subset, best_value = None, float("-inf")
    for size in range(1, len(names) + 1):
        for subset in combinations(names, size):
            value = project.objective(list(subset), quality, diversity, w, lam)

            if value > best_value + 1e-12:
                best_subset, best_value = list(subset), value

    return best_subset


def compare_group(names: list, quality: dict, hashes: dict, w: float, lam: float, distance_scale: float) -> dict:
    """
    Runs greedy and exhaustive selection on one group and compares them (runtime and objective)

    Args:
        names: list of filenames in one group
        quality: dict mapping filename to quality score
        hashes: dict mapping filename to pHash
        w: a float containing the diversity weight in [0, 1]
        lam: float containing cost of keeping one more photo
        distance_scale: a float containing the amount to scale distances by

    Returns:
        dict with j_greedy, j_optimal, gap, matches, n_greedy, n_optimal, ms_greedy, ms_optimal
    """
    names = sorted(names)

    start = time.perf_counter()
    greedy = project.greedy_selection(names, quality, hashes, w, lam, distance_scale)
    ms_greedy = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    optimal = exhaustive_best_subset(names, quality, hashes, w, lam, distance_scale)
    ms_optimal = (time.perf_counter() - start) * 1000

    diversity = project.calculate_pairwise_diversity(names, hashes, distance_scale)
    j_greedy = project.objective(greedy, quality, diversity, w, lam)
    j_optimal = project.objective(optimal, quality, diversity, w, lam)

    gap = max(0.0, j_optimal - j_greedy)
    return {"j_greedy": j_greedy, "j_optimal": j_optimal, "gap": gap, "matches": gap <= MATCH_TOLERANCE,
            "n_greedy": len(greedy), "n_optimal": len(optimal),
            "ms_greedy": ms_greedy, "ms_optimal": ms_optimal}


def run_experiment3(pred_groups: list, hashes: dict, features: dict, threshold: int) -> dict:
    """
    Compare greedy and exhaustive selection on every predicted group for every parameter combination

    Args:
        pred_groups: list of predicted groups
        hashes: dict mapping filename to pHash
        features: dict mapping filename to its sharpness/exposure scores
        threshold: the grouping threshold

    Returns:
        dict with "groups" (the compared groups), "records" (one per group and setting)
    """
    groups = [sorted(g) for g in pred_groups if len(g) >= 2]
    n_singletons = sum(1 for g in pred_groups if len(g) == 1)

    records = []
    for sharpness_w in exp2.SHARPNESS_WEIGHTS:
        quality = project.quality_scores(features, {i: g for i, g in enumerate(groups)}, sharpness_w)

        for w, lam in product(exp2.DIVERSITY_WEIGHTS, exp2.LAMBDAS):
            for index, group in enumerate(groups):
                record = compare_group(group, quality, hashes, w, lam, threshold)
                record.update({"group": index, "size": len(group), "sharpness_w": sharpness_w, "w": w, "lam": lam})
                records.append(record)

    return {"groups": groups, "records": records, "n_singletons": n_singletons}


def agreement_rate(records: list) -> float:
    """Share of records where greedy matched the optimum."""
    return sum(r["matches"] for r in records) / len(records)


def agreement_by_setting(records: list) -> dict:
    """
    Agreement rate for each (w, lam), pooled over sharpness weights and groups

    Args:
        records: list containing records for each group
    
    Returns:
        dict mapping (w, lam) to the corresponding agreement rate
    """
    table = {}
    for w in exp2.DIVERSITY_WEIGHTS:
        for lam in exp2.LAMBDAS:
            cell = [r for r in records if r["w"] == w and r["lam"] == lam]

            if cell:
                table[(w, lam)] = sum(r["matches"] for r in cell) / len(cell)

    return table


def runtime_by_size(records: list) -> dict:
    """
    Find the mean runtime in ms by group size

    Args:
        records: list containing records for each group
    
    Returns:
        a dict mapping group size to runtime details
    """
    table = {}
    for size in sorted({r["size"] for r in records}):
        subset = [r for r in records if r["size"] == size]

        table[size] = {"n_groups": len({r["group"] for r in subset}), 
                       "ms_greedy": mean(r["ms_greedy"] for r in subset), 
                       "ms_optimal": mean(r["ms_optimal"] for r in subset)}
        
    return table


def plot_experiment3(records: list, out_path: Path) -> None:
    fig, (ax_heat, ax_time) = plt.subplots(1, 2, figsize=(12, 4.5))

    agreement = agreement_by_setting(records)
    grid=[]
    for w in exp2.DIVERSITY_WEIGHTS:
        row = []
        for lam in exp2.LAMBDAS:
            row.append(agreement.get((w, lam), float("nan")))
        grid.append(row)
    present = [v for row in grid for v in row if v == v]
    image = ax_heat.imshow(grid, vmin=min(0.8, min(present)), vmax=1.0, cmap="Blues")
    ax_heat.set_xticks(range(len(exp2.LAMBDAS)), labels=[str(x) for x in exp2.LAMBDAS])
    ax_heat.set_yticks(range(len(exp2.DIVERSITY_WEIGHTS)), labels=[str(x) for x in exp2.DIVERSITY_WEIGHTS])
    ax_heat.set_xlabel("lamda")
    ax_heat.set_ylabel("w (diversity weight)")
    ax_heat.set_title("Greedy vs. Exhaustive Search")
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            if value == value:
                ax_heat.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=8, color="white" if value > 0.6 else "black")
    fig.colorbar(image, ax=ax_heat)

    table = runtime_by_size(records)
    sizes = list(table)
    ax_time.plot(sizes, [table[s]["ms_greedy"] for s in sizes], marker="o", label="greedy")
    ax_time.plot(sizes, [table[s]["ms_optimal"] for s in sizes], marker="o", label="exhaustive")
    ax_time.set_yscale("log")
    ax_time.set_xlabel("Group size (# of images)")
    ax_time.set_ylabel("Mean runtime per group (ms, log scale)")
    ax_time.set_title("Runtime by group size")
    ax_time.legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    paths = project.get_images(project.RAW_DIR)
    hashes = project.compute_hashes(paths)
    features = project.compute_features(paths)

    pred_groups = exp2.predicted_groups(sorted(hashes), hashes, project.FINAL_THRESHOLD)

    result = run_experiment3(pred_groups, hashes, features, project.FINAL_THRESHOLD)
    plot_experiment3(result["records"], Path("figures/experiment3.png"))

if __name__ == "__main__":
    main()