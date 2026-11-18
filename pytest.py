from pathlib import Path

import experiment1 as exp1
import project

RAW_DIR = Path("data/raw")

def pairwise() -> None:
    # compute pairwise metrics
    paths = project.get_images(RAW_DIR)
    hashes = project.compute_hashes(paths)
    groups = project.group_images(hashes, 18)
    _, group_of, _ = project.load_labels()
    precision, recall, fscore = exp1.compute_pairwise_metrics(group_of, groups)
    print("Real Data:")
    print(f"Precision: {precision:.2f}, Recall: {recall:.2f}, F1-Score: {fscore:.2f}")

    pred_groups = [["A", "B"], ["C", "D", "E"]]
    true_group_of = {"A": 1, "B": 1, "C": 1, "D": 2, "E": 2}
    precision, recall, fscore = exp1.compute_pairwise_metrics(true_group_of, pred_groups)
    print("\nSmall Example: ")
    print(f"Precision: {precision:.2f}, Recall: {recall:.2f}, F1-Score: {fscore:.2f}")

    pred_groups = [["A", "B", "C"], ["D", "E"]]
    true_group_of = {"A": 1, "B": 1, "C": 1, "D": 2, "E": 2}
    precision, recall, fscore = exp1.compute_pairwise_metrics(true_group_of, pred_groups)
    print("\nSmall Example: (pred = truth so F1=1)")
    print(f"Precision: {precision:.2f}, Recall: {recall:.2f}, F1-Score: {fscore:.2f}")

def split() -> None:
    # testing k-fold splitting
    true_groups, _ , _ = project.load_labels()
    folds = project.load_folds(true_groups)
    n_folds = max(folds.values()) + 1

    print(f"{'fold':>4} {'groups':>7} {'photos':>7} {'same-group pairs':>17}")
    for fold in range(n_folds):
        groups = [g for g, f in folds.items() if f == fold]
        sizes = [len(true_groups[g]) for g in groups]
        pairs = sum(k * (k - 1) // 2 for k in sizes)
        print(f"{fold:>4} {len(groups):>7} {sum(sizes):>7} {pairs:>17}")
    
    #print(project.get_fold_names(true_groups, folds, 1))

def run_experiment1() -> None:
    paths = project.get_images(RAW_DIR)
    hashes = project.compute_hashes(paths)

    # Test the results on threshold = 10
    print("Threshold 10 results:")
    exp1.calculate_thresholds(hashes, 5, [10])

    thresholds = [2,4,6,8,10,12,14,16,18,20,22,24,26]
    exp1.calculate_thresholds(hashes, 5, thresholds)

def test_quality_scores() -> None:
    groups, _, _ = project.load_labels()
    paths = project.get_images(RAW_DIR)

    features = project.compute_features(paths)
    scores = project.quality_scores(features, groups)

    print(dict(sorted(scores.items())))

if __name__ == "__main__":
    test_quality_scores()
    