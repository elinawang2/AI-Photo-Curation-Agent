import json
from pathlib import Path
from statistics import mean

import experiment1 as exp1
import experiment2 as exp2
import project

DEMO_DIR = Path("data/demo")
RESULTS_PATH = Path("results/demo_results.json")
DEMO_LABELS_PATH = Path("data/demo_labels.json")
METHODS = ["keep-all", "random", "sharpest-only", "quality-diversity"]


def group_images(hashes: dict, features: dict, params: dict, threshold: int) -> tuple:
    """
    Run the final algorithm: group the images, get quality scores, and select images to keep

    Args:
        hashes: dict mapping filename to pHash
        features: dict mapping filename to its sharpness/exposure scores
        params: dict containing the final tuned parameters ("sharpness_w", "w", "lam")
        threshold: the final grouping threshold, also used as the diversity scale

    Returns:
        the predicted groups, quality scores, and the set of kept filenames
    """
    groups = exp2.predicted_groups(sorted(hashes), hashes, threshold)
    quality = project.quality_scores(features, {i: g for i, g in enumerate(groups)}, params["sharpness_w"])
    kept = exp2.select_in_groups(groups, quality, hashes, params["w"], params["lam"], threshold)

    return groups, quality, kept


def storage_freed(kept: set, size_of: dict) -> dict:
    """
    Calculate the number of discarded photos and MB freed if everything not kept were deleted

    Args:
        kept: a set of kept filenames
        size_of: a dict mapping filename to size (in Bytes)

    Returns:
        dict containing "photos_discarded", "mb_freed", "mb_total"
    """
    total_bytes = sum(size_of.values())
    kept_bytes = sum(size_of[n] for n in kept)

    return {"photos_discarded": len(size_of) - len(kept),
            "mb_freed": (total_bytes - kept_bytes) / 1_000_000,
            "mb_total": total_bytes / 1_000_000}


def evaluate(groups: list, kept: set, features: dict, is_keep: dict, group_of: dict, size_of: dict) -> dict:
    """
    Score the final algorithm and the baselines against the ground-truth labels

    Args:
        groups: a 2D list containing all filenames in each group
        kept: a set of kept filenames
        features: a dict mapping filename to its sharpness/exposure scores
        is_keep: dict mapping filename to boolean (True if labeled as keep)
        group_of: a dict mapping filename to group ID
        size_of: a dict mapping filename to size (in Bytes)

    Returns:
        dict containing the results - 
        {"grouping": {precision, recall, f1}, "methods": {method: keep metrics}} 
        where each method's metrics contain (precision, recall, f1, photos_kept, saved fractions, MB)
    """
    names = sorted(n for group in groups for n in group)

    # evaluate keep-all, sharpest-only, quality-diversity methods
    methods = {
        "keep-all": exp2.evaluate_keep(exp2.keep_all(groups), names, is_keep, size_of),
        "sharpest-only": exp2.evaluate_keep(exp2.keep_sharpest(groups, features), names, is_keep, size_of),
        "quality-diversity": exp2.evaluate_keep(kept, names, is_keep, size_of),
    }

    # evaluate random method across 20 draws
    draws = []
    for k in exp2.random_draws(groups, seed=exp2.RANDOM_SEED):
        draws.append(exp2.evaluate_keep(k, names, is_keep, size_of))
    methods["random"] = {metric: mean(d[metric] for d in draws) for metric in draws[0]}

    # compute metrics
    precision, recall, f1 = exp1.compute_pairwise_metrics(group_of, groups)

    return {"grouping": {"precision": precision, "recall": recall, "f1": f1}, "methods": methods}


def print_results(groups: list, quality: dict, kept: set, is_keep: dict=None) -> None:
    """
    Print image groupings and quality scores 

    Args:
        groups: a 2D list containing all filenames in each group
        quality: a dict mapping filename to its quality score
        kept: a set of kept filenames
        is_keep: dict mapping filename to boolean (True if labeled as keep)
    """
    for index, group in enumerate(groups, start=1):
        print(f"\nGroup {index} ({len(group)} photo{'s' if len(group) != 1 else ''})")

        for name in sorted(group, key=lambda n: (-quality[n], n)):
            decision = "KEEP   " if name in kept else "discard"
            line = f"  {name:<22} quality {quality[name]:.2f}  {decision}"

            if is_keep is not None:
                line += f"  [true label: {'keeper' if is_keep[name] else 'discard'}]"
                if (name in kept) != is_keep[name]:
                    line += "  <-- differs"
                
            print(line)


def print_evaluation(result: dict) -> None:
    """
    Print the grouping score and the keep-decision table (similar to Experiment 4)
    """
    g = result["grouping"]

    print(f"\nGrouping (pairwise): precision {g['precision']:.2f}, recall {g['recall']:.2f}, F1 {g['f1']:.2f}")
    print(f"\n{'method':<19}{'F1':>7}{'precision':>11}{'recall':>8}{'kept':>7}{'photos saved':>14}{'MB saved':>10}")

    for method in METHODS:
        m = result["methods"][method]
        print(f"{method:<19}{m['f1']:>7.2f}{m['precision']:>11.2f}{m['recall']:>8.2f}{m['photos_kept']:>7.1f}"
              f"{m['saved_fraction_photos']:>14.0%}{m['mb_saved']:>10.1f}")


def main():
    threshold = project.FINAL_THRESHOLD

    # Use training set to tune final parameters
    train_paths = project.get_images(project.RAW_DIR)
    train_hashes = project.compute_hashes(train_paths)
    train_features = project.compute_features(train_paths)
    _, _, train_keep = project.load_labels()
    params, f1 = exp2.tune_final(train_hashes, train_features, train_keep, threshold)
    print(f"Final Training F1: {f1:.6f}")

    # Load the demo photos and labels
    demo_paths = project.get_images(DEMO_DIR)
    _, group_of, demo_keep = project.load_labels(DEMO_LABELS_PATH)
    demo_hashes = project.compute_hashes(demo_paths)
    demo_features = project.compute_features(demo_paths)

    # Print predicted groupings and keep/discard selections
    groups, quality, kept = group_images(demo_hashes, demo_features, params, threshold)
    size_of = exp2.file_sizes(demo_paths)
    print_results(groups, quality, kept, demo_keep)

    # Display the storage summary (if the discarded photos were deleted to free storage)
    freed = storage_freed(kept, size_of)
    print(f"\nKeeping {len(kept)} of {len(size_of)} photos would free {freed['mb_freed']:.1f} MB "
          f"of {freed['mb_total']:.1f} MB ({freed['photos_discarded']} photos discarded)")

    # Evaluate against the demo labels
    evaluation = None
    if demo_keep is not None:
        evaluation = evaluate(groups, kept, demo_features, demo_keep, group_of, size_of)
        print_evaluation(evaluation)

    # save to json results file
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump({"threshold": threshold, "settings": params, "groups": groups, "kept": sorted(kept), "storage": freed, "evaluation": evaluation}, f, indent=2)


if __name__ == "__main__":
    main()