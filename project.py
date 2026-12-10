import random
from PIL import Image
import imagehash
from pathlib import Path
import json
import cv2
from itertools import combinations
import numpy as np

SEED = 32
N_FOLDS = 5
EXTENSIONS = {".jpg", ".jpeg", ".png"}
RAW_DIR = Path("data/raw")
LABELS_PATH = Path("data/labels.json")
FOLDS_PATH = Path("data/folds.json")
MAX_SIDE = 1024

# exposure limits
CLIP_LOW = 5
CLIP_HIGH = 250
LOW_PERCENTILE = 1
HIGH_PERCENTILE = 99

# Final parameters
FINAL_THRESHOLD = 18
SHARPNESS_WEIGHT = 0.9
DIVERSITY_WEIGHT = 0.5
LAMBDA = 0.4

def get_images(path: Path) -> list:
    # get image paths from the folder path
    paths = []
    for p in path.rglob("*"):
        if p.is_file() and (p.suffix.lower() in EXTENSIONS):
            paths.append(p)

    return paths

def compute_hashes(paths: list, hash_size: int=8) -> dict:
    """
    This function loads the images from the data folder and computes the phash value for each

    Args:
        path: the path to the data/raw folder than contains the group folders

    Returns:
        hashes: dict that maps filename -> pHash 
    """
    # compute the phash for each image path
    hashes = {}
    paths.sort()
    for p in paths:
        phash = imagehash.phash(Image.open(p), hash_size)
        hashes[p.name] = phash

    return hashes

def group_images(hashes: dict, threshold: int=18) -> list:
    """
    Group images that have a Hamming distance below the threshold

    Args:
        hashes: dict that maps filename -> pHash 
        threshold: int that contains the distance threshold

    Returns:
        groups: a 2D list that results from grouping images using the threshold
    """
    if not hashes:
        return None

    groups = []
    reps = [] # same as group but holds dicts to show the rep image for each group
    for name in sorted(hashes):
        h = hashes[name]
        # using representative clustering for reps
        # return a plain list for groups
        for index, g in enumerate(reps):
            names = groups[index]
            if h - g["rep"] <= threshold:       # h - g["rep"] is the hamming distance between current image and the rep of group g
                g["members"].append(name)
                names.append(name)
                break

        else:
            groups.append([name])
            reps.append({"rep": h, "members": [name]})

    # only return groups since reps was only used to keep track of the representative hash for each group
    return groups

def load_labels(labels_path: Path = LABELS_PATH) -> tuple:
    """
    Load the ground truth labels from a saved file

    Args:
        labels_path: Path that contains the ground truth labels

    Returns:
        groups: dict that maps group ID -> list of filenames in the group
        group_of: dict that maps filename -> group ID
        is_keep: dict that maps filename -> boolean (true if photo is labeled as keep)
    """
    groups = {} # a dict of the group ID :filenames in group
    group_of = {} # a dict of filename:group ID
    is_keep = {} # a dict of filename: is a keep

    with open(labels_path) as f:
        raw = json.load(f)

    # for each group in json 
    for group_id, entry in raw.items():
        if not isinstance(entry, dict):
            print(f"Entry for group {group_id} is not a dict")

        # get all photos and kept photos, use empty list as default
        photos = entry.get("photos", [])
        keep = entry.get("keep", [])

        if not photos:
            print(f"Photos for group {group_id} is empty")
        if not keep:
            print(f"Keeps for group {group_id} is empty")
        for k in keep:
            if k not in photos:
                print(f"{group_id}: keeper {k} is not in this group's photos")

        names = []  # a list of filenames in the current group
        for p in photos:
            name = Path(p).name # get photo name from path
            group_of[name] = group_id
            is_keep[name] = p in keep # whether or not the photo is labeled as keep
            names.append(name)

        groups[group_id] = names

    return groups, group_of, is_keep

def make_folds(groups: dict, n_folds: int = N_FOLDS, seed: int = SEED) -> dict:
    """
    Create folds for cross validation. Save folds to json file so that the same folds are used for all experiments and learning.

    Args: 
        groups: the ground truth -  a dict of the group ID mapping to filename
        n_folds: number of folds to be used for the k-fold cross validation - int
        seed: random seed - int

    Returns:
        folds: a dict mapping group ID -> fold number
    """
    if len(groups) < n_folds:
        print(f"There is less groups ({len(groups)}) than folds ({n_folds}).")
        return None

    rand = random.Random(seed)

    # split the single groups evenly
    multi = []
    singles = []
    for g, names in groups.items():
        if len(names) > 1:
            multi.append(g)
        else:
            singles.append(g)

    multi.sort()
    singles.sort()
    rand.shuffle(multi)
    rand.shuffle(singles)

    folds = {}
    for i, group_id in enumerate(multi + singles):
        folds[group_id] = i % n_folds   # split the groups evenly into n folds

    return folds

def load_folds(groups: dict, path: Path = FOLDS_PATH, n_folds: int = N_FOLDS, seed: int = SEED) -> dict:
    """
    Load folds from saved file or save new folds if the path does not exist

    Args:
        groups: dict that maps group ID -> list of filenames
        path: Path that contains the saved folds
        n_folds: int that holds the number of folds
        seed: int that holds the random seed

    Returns: 
        folds: a dict mapping group ID -> fold
    """
    # it exists, load json containing folds
    if path.exists():
        with open(path) as f:
            folds = json.load(f)

        if set(folds) != set(groups):
            print("The folds and labeled groups do not match.")

            return None

        return folds

    # create new folds if path does not exist
    folds = make_folds(groups, n_folds, seed)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(folds, f, indent=2, sort_keys=True)

    return folds

def get_fold_names(groups: dict, folds: dict, test_fold: int) -> tuple:
    """
    For the given fold, create a sorted list of training/test filenames

    Args:
        groups: dict that maps group ID -> list of filenames
        folds: dict that maps group ID -> fold
        test_fold: int that holds the current test fold

    Returns:
        train, test: two sorted lists containing the names of all files in the training/test set
    """
    train, test = [], []
    for group_id, names in groups.items():
        if folds[group_id] == test_fold: # add filenames to test set if the group IDs match
            test.extend(names)
        else: # otherwise add filenames to the test set
            train.extend(names)

    return sorted(train), sorted(test)

def compute_features(paths: list) -> dict:
    """
    Compute sharpness and exposure scores for each image in paths

    Args:
        paths: list of paths to images in the dataset

    Returns:
        features: a dict mapping file name -> a dict containing its sharpness and exposure scores {"sharpness", "exposure"}
    """
    features = {}
    for path in sorted(paths):
        image = cv2.imread(str(path))
        if image is None:
            print(f"Could not open image at path {path}")
            return None

        # convert image to grayscale
        # grayscales allows us to evaluate intensity changes without considering the color factor (common practice)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        scale = min(1.0, MAX_SIDE / max(height, width)) # resize image if the longest side exceeds MAX_SIDE

        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale)

        # compute sharpness
        # calculates the second spatial derivative of the image 
        # then take the variance of the Laplacian values
        var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # compute exposure
        # calculate how far the mean intensity is from 128
        mean_term = 1.0 - abs(float(gray.mean()) - 128.0) / 128.0
        clipped_fraction = float(((gray < CLIP_LOW) | (gray > CLIP_HIGH)).mean()) # the fraction of pixels that are very dark/light
        low, high = np.percentile(gray, [LOW_PERCENTILE, HIGH_PERCENTILE])  
        range_term = float(high - low) / 255.0  # the range of intensities that are inside the low-high percentile
        exp = mean_term * (1.0 - clipped_fraction) * range_term # combine all 3

        features[path.name] = {"sharpness": float(var), "exposure": exp}

    return features

def ratio_to_best(values: dict) -> dict:
    """
    Divide each value by the group's best (largest) value, giving scores in (0, 1]
    This function scores the lowest scoring image above 0; when selecting, 
    this ensures the lowest scoring image can still be chosen if the image is different enough

    Args:
        values: dict mapping feature type (ex. sharpness) -> its corresponding value

    Return: 
        a dict mapping features -> the normalized value
    """
    best = max(values.values())
    if best <= 0:
        return {name: 1.0 for name in values}
    
    return {name: value / best for name, value in values.items()}

def quality_scores(features: dict, groups: dict, sharpness_w: float=SHARPNESS_WEIGHT) -> dict:
    """
    Combine the normalized sharpness and exposure given sharpness weight to produce the overall quality score
    The score is relative to the best value in each group; 1 means best on both features, and 0 only occurs if a photo's raw values are 0
    Any single-group images are scored 1.0

    Args:
        features: dict that maps filename -> a dict containing sharpness and exposure {"sharpness", "exposure"}
        groups: dict that maps group ID -> list of filenames in that group
        sharpness_w: float that holds the weight of sharpness in range [0, 1] (exposure weight = 1 - sharpness weight)
    
    Returns:
        scores: dict that maps filename -> quality score in [0, 1]
    """
    scores = {}
    for names in groups.values():
        # normalize the sharpness and exposure scores
        s = ratio_to_best({n: features[n]["sharpness"] for n in names})
        e = ratio_to_best({n: features[n]["exposure"] for n in names})

        for n in names:
            # calculate quality score for each image using the sharpness weight
            # Quality score = (w * sharpness) + ((1-w) * exposure)
            scores[n] = sharpness_w * s[n] + (1.0 - sharpness_w) * e[n]

    return scores

def calculate_pairwise_diversity(names: list, hashes: dict, distance_scale: float) -> dict:
    """
    Scaled pHash distance between every pair of images in [0, 1] 

    Args:
        names: the images in one group
        hashes: dict that maps filename -> pHash
        distance_scale: distance to be scaled

    Returns:
        diversity: dict that contains the scaled diversity for each pair (2D)
    """
    diversity = {n: {} for n in names}
    for a, b in combinations(names, 2):
        # diversity is the scaled Hamming Distance between two images
        value = min(int(hashes[a] - hashes[b]) / distance_scale, 1.0)
        diversity[a][b] = value
        diversity[b][a] = value

    return diversity


def objective(group: list, quality: dict, diversity: dict, w: float, lam: float) -> float:
    """
    J(S) for one group

    Args:
        group: a list of kept images for current group
        quality: dict that maps filename -> quality score
        diversity: dict containing the scaled diversity for each pair
        w: float containing the diversity weight
        lam: float containing the lambda value 

    Returns:
        the objective value for the given subset
    """
    total = 0.0
    for c in group:
        others = [diversity[c][s] for s in group if s != c]
        d = min(others) if others else 1.0  # the minimum diversity - the most similar image to c

        total += quality[c] * ((1.0 - w) + w * d) # calculate quality-diversity: Quality * ((1-w) + (w * d))

    return total - lam * len(group) # subtract the storage weight


def greedy_selection(names: list, quality: dict, hashes: dict, w: float, lam: float, distance_scale: float) -> list:
    """Greedy selection that keeps the best image, then keep adding the image that raises J most

    Args:
        names: list of filenames in a group
        quality: a dict mapping filename -> quality score
        hashes: a dict mapping filename -> pHash
        w: a float in [0,1] containing the hyperparameter
        lam: a float containing the hyperparameter, must be >= 0
        distance_scale: a float containing the amount to scale distances by, must be > 0

    Returns:
        The kept filenames in the order they were added (the best image first)
    """
    names = sorted(names)
    # automatically keep single image groups
    if len(names) == 1:
        return names[:]

    diversity = calculate_pairwise_diversity(names, hashes, distance_scale)
    # choose the best initial image
    best_first = max(names, key=lambda n: (quality[n], -names.index(n))) # choose the first name for ties
    kept = [best_first]

    # calculate the objecive for the inital image
    current = objective(kept, quality, diversity, w, lam)

    while True:
        best_name, best_gain = None, 0.0

        # for every image that has not been selected
        for c in names:
            if c in kept:
                continue

            gain = objective(kept + [c], quality, diversity, w, lam) - current
            if gain > best_gain:    # update the best gain, if improved
                best_name, best_gain = c, gain

        if best_name is None:
            return kept # no more gain, no more images to keep
        
        kept.append(best_name)
        current += best_gain

if __name__ == "__main__":
    paths = get_images(RAW_DIR)
    hashes = compute_hashes(paths)
    groups = group_images(hashes, 18)
    #true_groups, group_of, is_keep = load_labels()
    for g in groups:
        print(g)