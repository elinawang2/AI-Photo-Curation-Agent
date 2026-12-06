import random
from pathlib import Path
import json
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import project

BYTES_PER_MB = 1_000_000
SHARPNESS_WEIGHTS = [0.5, 0.7, 0.9, 1.0]
DIVERSITY_WEIGHTS = [0.0, 0.25, 0.5, 0.75]
LAMBDAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
RANDOM_SEED = 16 # Group number
RESULTS_PATH = Path("results/exp2_results.json")
METRICS = ["precision", "recall", "f1", "saved_fraction_photos", "saved_fraction_size", "mb_saved"]
METHODS = ["keep-all", "random", "sharpest-only", "quality-diversity"]
TIE_TOLERANCE = 1e-12 

def _check_groups(groups: list) -> None:
    """
    Raise ValueError if any group is empty

    Args:
        groups: list that contains the predicted groups of images
    """
    for group in groups:
        if not group:
            raise ValueError("a predicted group is empty")


def keep_all(groups: list) -> set:
    """
    Keep every photo

    Args:
        groups: list that contains the predicted groups of images

    Returns:
        A set of the kept filenames
    """
    _check_groups(groups)

    kept = set()
    for group in groups:
        for name in group:
            kept.add(name)

    return kept


def keep_random(groups: list, seed: int) -> set:
    """
    Keep one randomly chosen photo from each group

    Args:
        groups: list that contains the predicted groups of images
        seed: int that contains the seed for Random
    
    Returns:
        A set of the kept filenames
    """
    _check_groups(groups)
    
    rand = random.Random(seed)
    kept = set()
    for group in sorted(groups, key=min):
        kept.add(rand.choice(sorted(group)))

    return kept


def random_draws(groups: list, n_draws: int=20, seed: int=0) -> list:
    """
    Several independent random baselines (seeds seed, seed + 1, ...), so a result can be averaged over draws 
    instead of depending on one lucky or unlucky pick
    
    Args:
        groups: list that contains the predicted groups of images
        n_draws: an int that contains the number of draws 
        seed: int that contains the seed for Random
        
    Returns:
        a list that contains the kept filenames for each draw
    """
    return [keep_random(groups, seed + i) for i in range(n_draws)]


def keep_sharpest(groups: list, features: dict) -> set:
    """
    Keep the photo with the highest raw sharpness in each group (ties go to the earliest filename)

    Args:
        groups: list that contains the predicted groups of images
        features: dict that maps filename to its sharpness/exposure scores

    Returns:
        A set of the kept filenames
    """
    _check_groups(groups)

    kept = set()
    for group in groups:
        names = sorted(group)
        kept.add(max(names, key=lambda n: (features[n]["sharpness"], -names.index(n))))

    return kept

def keep_precision_recall_f1(kept: set, names: list, is_keep: dict) -> tuple:
    """
    Precision, recall, and F1 of the keep decisions on one set of photos

    Args:
        kept: filenames the method chose to keep
        names: list of filenames to evaluate
        is_keep: dict mapping filename to a boolean (true if image is labeled as keep)

    Returns:
        prevision, recall and f1 scores for the given list of images
    """
    evaluated = set(names)
    outside = kept - evaluated
    if outside:
        raise ValueError(f"kept photos that are not in the evaluated set: {sorted(outside)}")

    true_keepers = {n for n in evaluated if is_keep[n]}
    true_positives = len(kept & true_keepers)
    precision = true_positives / len(kept) if kept else 0.0
    recall = true_positives / len(true_keepers) if true_keepers else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0

    return precision, recall, f1

def predicted_groups(names: list, hashes: dict, threshold: int) -> list:
    return project.group_images({n: hashes[n] for n in names}, threshold)


def file_sizes(paths: list) -> dict:
    """
    Gets the size of files in paths

    Args:
        path: list of paths to get the size of

    Returns:
        a dict mapping filename to size (in Bytes)
    """
    sizes = {}
    for path in paths:
        sizes[path.name] = path.stat().st_size

    return sizes


def storage_summary(kept: set, names: list, size_of: dict) -> dict:
    """
    How much storage the kept set saves compared with keeping every evaluated photo

    Args:
        kept: filenames the method chose to keep
        names: list of filenames to evaluate
        size_of: dict mapping filename to size

    Returns:
        saved_fraction_photos: share of photos discarded
        saved_fraction_size:   share of total file size discarded
        mb_saved, mb_total:    sizes in MB
    """
    evaluated = set(names)
    outside = kept - evaluated
    if outside:
        raise ValueError(f"kept photos that are not in the evaluated set: {sorted(outside)}")

    total_bytes = sum(size_of[n] for n in evaluated)
    kept_bytes = sum(size_of[n] for n in kept)

    return {
        "saved_fraction_photos": 1 - len(kept) / len(evaluated),
        "saved_fraction_size": 1 - kept_bytes / total_bytes if total_bytes else 0.0,
        "mb_saved": (total_bytes - kept_bytes) / BYTES_PER_MB,
        "mb_total": total_bytes / BYTES_PER_MB,
    }


def evaluate_keep(kept: set, names: list, is_keep: dict, size_of: dict) -> dict:
    """
    Everything recorded per method per fold: keep precision, recall, F1, and storage saved

    Args:
        kept: filenames the method chose to keep
        names: list of filenames to evaluate
        is_keep: dict mapping filename to a boolean (true if image is labeled as keep)
        size_of: dict mapping filename to size

    Returns:
        a dict that contains all metrics and storage information
    """
    precision, recall, f1 = keep_precision_recall_f1(kept, names, is_keep)

    result = {"precision": precision, "recall": recall, "f1": f1, "photos_kept": len(kept)}
    result.update(storage_summary(kept, names, size_of))

    return result

def select_in_groups(groups: list, quality: dict, hashes: dict, w: float, lam: float, distance_scale: float) -> set:
    """
    Run the greedy selection inside every group and return all kept photos
    """
    kept = set()
    for group in groups:
        kept.update(project.greedy_selection(group, quality, hashes, w, lam, distance_scale))

    return kept

def tune(train_groups: list, train_names: list, hashes: dict, features: dict, is_keep: dict, distance_scale: float) -> tuple:
    """
    Grid-search the selection settings to keep the best F1 on the training photos

    Args:
        train_groups: a list containing groups in the fold
        train_names: a list containing filenames in the fold
        hashes: a dict mapping filename to pHash
        features: dict that maps filename to a dict containing sharpness and exposure
        is_keep: dict mapping filename to a boolean (true if image is labeled as keep)
        distance_scale: a float containing the amount to scale distances by (in diversity calculations), must be > 0

    Returns:
        the best settings (sharpness, w, and lambda), the training F1 they reached
    """
    best_f1, best_kept, best_params = None, None, None
    for sharpness_w in SHARPNESS_WEIGHTS:
        quality = project.quality_scores(features, {i: g for i, g in enumerate(train_groups)}, sharpness_w)

        for w, lam in product(DIVERSITY_WEIGHTS, LAMBDAS):
            kept = select_in_groups(train_groups, quality, hashes, w, lam, distance_scale)
            _, _, f1 = keep_precision_recall_f1(kept, train_names, is_keep)

            better = best_f1 is None or f1 > best_f1 + TIE_TOLERANCE
            # if there is a tie, keep the combination that keeps less photos (less storage with same result is favorable)
            tied_but_smaller = (best_f1 is not None and abs(f1 - best_f1) <= TIE_TOLERANCE and len(kept) < best_kept)

            if better or tied_but_smaller:
                best_f1, best_kept = f1, len(kept)
                best_params = {"sharpness_w": sharpness_w, "w": w, "lam": lam}

    return best_params, best_f1

def tune_final(hashes: dict, features: dict, is_keep: dict, threshold: int) -> tuple:
    """
    Grid-search the selection settings on all labeled photos (no folds), to be used for the final parameters

    Args:
        hashes: dict mapping filename to pHash (all labeled photos)
        features: dict mapping filename to its sharpness/exposure scores
        is_keep: dict mapping filename to True if the photo is labeled a keeper
        threshold: the final grouping threshold; also used as the diversity scale

    Returns:
        the chosen settings as {"sharpness_w", "w", "lam"}, and the F1 they reach on the same photos
    """
    names = sorted(is_keep)
    groups = predicted_groups(names, hashes, threshold)
    return tune(groups, names, hashes, features, is_keep, threshold)

def evaluate_methods(groups: list, eval_names: list, params: dict, hashes: dict, features: dict, is_keep: dict, size_of: dict, distance_scale: float) -> dict:
    """
    Score each selection method one set of groups

    Args:
        groups: the groups the methods choose within (predicted or true)
        eval_names: the photos that count in the score
        params: a dict that maps the selection method to the tuned settings 
        hashes: a dict mapping filename to pHash
        features: dict that maps filename to a dict containing sharpness and exposure
        is_keep: dict mapping filename to a boolean (true if image is labeled as keep)
        size_of: dict mapping filename to size
        distance_scale: a float containing the amount to scale distances by (in diversity calculations), must be > 0

    Returns
        a dict that maps the selection method to set of kept images
    """
    quality = project.quality_scores(features, {i: g for i, g in enumerate(groups)}, params["sharpness_w"])
    keep_sets = {
        "keep-all": keep_all(groups),
        "sharpest-only": keep_sharpest(groups, features),
        "quality-diversity": select_in_groups(groups, quality, hashes, params["w"], params["lam"], distance_scale),
    }

    results = {}
    for name, kept in keep_sets.items():
        results[name] = evaluate_keep(kept, eval_names, is_keep, size_of)
        results[name]["kept"] = sorted(kept) # every photo the method kept in these groups

    # average over many draws for the keep-random method
    draws = random_draws(groups, seed=RANDOM_SEED)
    draw_scores = [evaluate_keep(kept, eval_names, is_keep, size_of) for kept in draws]

    results["random"] = {metric: mean(d[metric] for d in draw_scores) for metric in draw_scores[0]}
    results["random"]["kept"] = sorted(draws[0]) 

    return results

def true_groups_for(groups: dict, folds: dict, fold: int) -> tuple:
    """
    Ground-truth groups, split into training groups and test groups for one fold

    """
    train = [sorted(names) for group_id, names in sorted(groups.items()) if folds[group_id] != fold]
    test = [sorted(names) for group_id, names in sorted(groups.items()) if folds[group_id] == fold]

    return train, test

def run_fold(fold: int, mode: str, groups: dict, folds: dict, hashes: dict, features: dict, is_keep: dict, size_of: dict, threshold: int) -> dict:
    """
    Tune on the training images of one fold, then evaluate on its test images

    Args:
        mode: "predicted" (group with pHash) or "true" (use the labeled groups)
        threshold: this fold's Experiment 1 threshold; also the diversity scale
    """
    train_names, test_names = project.get_fold_names(groups, folds, fold)

    # split filenames into train/test groups for predictions and ground-truth
    if mode == "predicted":
        train_groups = predicted_groups(train_names, hashes, threshold)
        test_groups = predicted_groups(test_names, hashes, threshold)
    elif mode == "true":
        train_groups, test_groups = true_groups_for(groups, folds, fold)
    else:
        return None

    # get the best parameters and f1 for the current fold
    params, train_f1 = tune(train_groups, train_names, hashes, features, is_keep, threshold)

    # get a dict of the results for each selection method
    methods = evaluate_methods(test_groups, test_names, params, hashes, features, is_keep, size_of, threshold)
    
    return {"fold": fold, "mode": mode, "threshold": threshold, "params": params, "train_f1": train_f1, "n_train_photos": len(train_names), 
            "n_test_photos": len(test_names), "n_test_groups": len(test_groups), "methods": methods}


def run_experiment2(groups: dict, folds: dict, hashes: dict, features: dict, is_keep: dict, size_of: dict, fold_thresholds: dict) -> dict:
    n_folds = max(folds.values()) + 1

    results = {}

    # gets results for each combination of mode and each fold
    for mode in ("predicted", "true"):
        fold_results = []
        for fold in range(n_folds):
            fold_results.append(run_fold(fold, mode, groups, folds, hashes, features, is_keep, size_of, fold_thresholds[fold]) )

        results[mode] = fold_results

    return results

def print_method_summary(records: list, title: str) -> None:
    # calculate the mean metrics for each selection method
    summary = {}
    for method in METHODS:
        summary[method] = {}
        for metric in METRICS:
            values = [r["methods"][method][metric] for r in records]
            summary[method][metric] = {"mean": mean(values)}

    # print summary table headers
    print(f"\n------ {title} (mean over {len(records)} folds) ------")
    print(f"{'method':<19}{'F1':>14}{'precision':>14}{'recall':>14}{'saved (MB)':>14}")

    # print results for each method
    for method in METHODS:
        s = summary[method]
        cells = [f"{s[m]['mean']:.2f}" for m in
                 ("f1", "precision", "recall", "saved_fraction_size")]
        
        print(f"{method:<19}{cells[0]:>14}{cells[1]:>14}{cells[2]:>14}{cells[3]:>14}")
              
def main():
    paths = project.get_images(project.RAW_DIR)
    hashes = project.compute_hashes(paths)
    features = project.compute_features(paths)
    groups, _, is_keep = project.load_labels()
    folds = project.load_folds(groups)

    size_of = file_sizes(paths)
    fold_thresholds = {0: 20, 1: 18, 2: 18, 3: 18, 4: 18}

    output = {"all groups": run_experiment2(groups, folds, hashes, features, is_keep, size_of, fold_thresholds)}

    # print summary for predicted and true groups
    for _, by_mode in output.items():
        print_method_summary(by_mode["predicted"], "predicted groups")
        print_method_summary(by_mode["true"], "true groups")

    final_params, final_f1 = tune_final(hashes, features, is_keep, project.FINAL_THRESHOLD)
    print(f"\nFinal settings (tuned on all labeled photos, threshold {project.FINAL_THRESHOLD}): {final_params}")
    print(f"  F1 on those same photos: {final_f1:.2f} (not a held-out result, so do not report it as one)")

    # save results to a json file
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(output, f, indent=2)

if __name__ == "__main__":
    main()