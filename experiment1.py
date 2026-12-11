from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from itertools import combinations
from sklearn.metrics import precision_recall_fscore_support

import project

"""
Histograms
"""

def collect_distances(hashes: dict, group_of: dict[str, str]) -> tuple:
    """
    Split every pair's Hamming distance into same-group and different-group lists

    Args:
        hashes: dict mapping filename -> pHash
        group_of: dict mapping filename -> true group (folder name)

    Returns:
        (same_group_distances, different_group_distances)
    """
    same, different = [], []
    for a, b in combinations(sorted(hashes), 2):
        distance = int(hashes[a] - hashes[b]) # Hamming distance
        if group_of[a] == group_of[b]:
            same.append(distance)
        else:
            different.append(distance)
    return same, different


def plot_histogram(ax, same: list[int], different: list[int], hash_size: int=8) -> None:
    """
    Normalised histograms with one bin per integer distance
    """
    max_distance = hash_size * hash_size
    bins = np.arange(-0.5, max_distance + 1.5, 1)  

    if same:
        ax.hist(same, bins=bins, weights=np.full(len(same), 1 / len(same)),
                alpha=0.6, label=f"same group (n={len(same)})")
    if different:
        ax.hist(different, bins=bins, weights=np.full(len(different), 1 / len(different)),
                alpha=0.6, label=f"different group (n={len(different)})")

    ax.set_xlabel("Hamming distance")
    ax.set_ylabel("Fraction of pairs")
    ax.set_title(f"Distribution of Hamming Distance ({max_distance} bits)")
    ax.legend()

def create_histogram(paths: list) -> None:
    path = Path("figures/distance_histogram.png")
    group_of = {p.name: p.parent.name for p in paths}
    
    fig, ax = plt.subplots()
    hashes = project.compute_hashes(paths)
    same, different = collect_distances(hashes, group_of)
    plot_histogram(ax, same, different)
    
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)

"""
Pairwise Grouping Metrics
"""

def compute_pairwise_metrics(true_group_of: dict, pred_groups: list) -> tuple:
    """
    Computes the precision, recall and f1 for every pair of images in pred_groups (should match true_group_of)

    Args:
        true_group_of: a dict containing the true labels, mapping filename -> group ID
        pred_group: a 2D list that contains only the training data for a given fold

    Returns:
        precision, recall, fscore for the positive class, representing the images that were grouped together
    """
    # for each group list
    pred_group_of = {}
    for index, images in enumerate(pred_groups):
        for i in images:
            pred_group_of[i] = index

    true_match = [] # is the pair in the same group in ground truth
    pred_match = [] # is the pair in the same ground in predictions
    for a, b in combinations(sorted(pred_group_of), 2):
        if (pred_group_of[a] == pred_group_of[b]):
            pred_match.append(1)
        else:
            pred_match.append(0)

        if (true_group_of[a] == true_group_of[b]):
            true_match.append(1)
        else:
            true_match.append(0)

    precision, recall, fscore, _ = precision_recall_fscore_support(true_match, pred_match, average='binary')

    return precision, recall, fscore

def calculate_thresholds(hashes: dict, n_folds: int, thresholds: list) -> tuple:
    """
    Find the best threshold by calculating the precision, recall, and f1 over k-folds

    Args:
        hashes: dict that maps filename -> pHash
        n_folds: int that contains the number of folds
        thresholds: a list that contains the range of thresholds to consider 

    Returns:
        a dict that contains the per-fold results of training and test metrics, including the thresholds for each fold
    """
    # calculate metrics for each fold
    true_groups, groups_of , _ = project.load_labels()
    folds = project.load_folds(true_groups, n_folds=n_folds)

    results = []
    for fold in range(n_folds):
        train_names, test_names = project.get_fold_names(true_groups, folds, fold)

        # calculate the predictions using only the training set
        train_hashes = {n: hashes[n] for n in train_names}

        train_precision, train_recall, train_f1 = [], [], []
        for threshold in thresholds:
            groups = project.group_images(train_hashes, threshold)
            p, r, f = compute_pairwise_metrics(groups_of, groups)
            train_precision.append(p)
            train_recall.append(r)
            train_f1.append(f)

        # pick the best fscore and use that threshold for the test set
        # if there are multiple best scores, choose the first
        highest_f1 = max(train_f1)
        index = train_f1.index(highest_f1)
        best_threshold = thresholds[index]

        test_hashes = {n: hashes[n] for n in test_names}

        test_groups = project.group_images(test_hashes, best_threshold)
        test_precision, test_recall, test_f1 = compute_pairwise_metrics(groups_of, test_groups)

        results.append({"fold": fold, "threshold": best_threshold,
                "train_precision": train_precision, "train_recall": train_recall, "train_f1": train_f1,
                "test_precision": test_precision, "test_recall": test_recall, "test_f1": test_f1})

    plot_experiment1(results, Path("figures"), thresholds)

    return results

def plot_experiment1(results, out_dir: Path, thresholds: list) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = ["precision", "recall", "f1"]

    # Figure 1: ploot precision/recall/f1 over the thresholds
    fig, ax = plt.subplots(figsize=(7, 5))
    for metric in metrics:
        scores = np.array([r[f"train_{metric}"] for r in results])
        mean = scores.mean(axis=0)
        ax.plot(thresholds, mean, marker="o", label=metric)

    ax.set_xlabel("Threshold")
    ax.set_ylabel("Pairwise score (training groups)")
    ax.set_title("Mean over folds")
    ax.set_ylim(0, 1.02)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "exp1_mean_training_scores.png", dpi=150)
    plt.close(fig)

    # Figure 2: training F1 for each fold
    fig, ax = plt.subplots(figsize=(7, 5))
    for r in results:
        line, = ax.plot(thresholds, r["train_f1"], label=f"Fold {r['fold']}")
        best_index = thresholds.index(r["threshold"])
        best_f1 = r["train_f1"][best_index]
        ax.plot(r["threshold"], best_f1, marker="*", markersize=12,
                      color=line.get_color(), markeredgecolor="black")
        
    ax.set_xlabel("Threshold")
    ax.set_ylabel("F1 (training groups)")
    ax.set_title("Training F1 per fold")
    ax.set_ylim(0, 1.02)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_dir / "exp1_training_f1_per_fold.png", dpi=150)
    plt.close(fig)

    # Figure 3: held-out test scores per fold
    x = np.arange(len(results))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 5))
    for i, metric in enumerate(metrics):
        scores = [r[f"test_{metric}"] for r in results]
        ax.bar(x + (i - 1) * width, scores, width, label=metric)

    mean_f1 = np.mean([r["test_f1"] for r in results])
    ax.axhline(mean_f1, color="black", linestyle="--", label=f"Mean F1 = {mean_f1:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {r['fold']}\nT={r['threshold']}" for r in results])
    ax.set_ylabel("Pairwise score (held-out fold)")
    ax.set_title("Test folds (T = threshold chosen on training)")
    ax.set_ylim(0, 1.25)
    ax.legend(loc="upper center", ncol=4, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "exp1_held_out_test_scores.png", dpi=150)
    plt.close(fig)

def main():
    paths = project.get_images(Path("data/raw"))
    hashes = project.compute_hashes(paths)

    # Test the results on threshold = 10
    print("Threshold 10 results:")
    calculate_thresholds(hashes, 5, [10])

    thresholds = [2,4,6,8,10,12,14,16,18,20,22,24,26]
    calculate_thresholds(hashes, 5, thresholds)

if __name__ == "__main__":
    main()