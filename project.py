import random
from PIL import Image
import imagehash
from pathlib import Path
import json
import cv2

SEED = 32
N_FOLDS = 5
EXTENSIONS = {".jpg", ".jpeg", ".png"}
RAW_DIR = Path("data/raw")
LABELS_PATH = Path("data/labels.json")
FOLDS_PATH = Path("data/folds.json")
CLIP_LOW = 5
CLIP_HIGH = 250
MAX_SIDE = 1024
SHARPNESS_WEIGHT = 0.7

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

    Return:
        a 2D list that results from grouping images using the threshold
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

    return groups

def load_labels(labels_path: Path = LABELS_PATH) -> tuple:
    """
    Load the ground truth labels from a saved file

    Args:
        labels_path: Path that contains the ground truth labels

    Return:
        groups: dict that maps group ID -> list of filenames in the group
        group_of: dict that maps filename -> group ID
        is_keep: dict that maps filename -> boolean (true if photo is labeled as keep)
    """
    groups = {} # a dict of the group ID :filenames in group
    group_of = {} # a dict of filename:group ID
    is_keep = {} # a dict of filename: is a keep

    with open(labels_path) as f:
        raw = json.load(f)

    # for each group 
    for group_id, entry in raw.items():
        if not isinstance(entry, dict):
            print(f"Entry for group {group_id} is not a dict")

        photos = entry.get("photos", [])
        keep = entry.get("keep", [])

        if not photos:
            print(f"Photos for group {group_id} is empty")
        if not keep:
            print(f"Keeps for group {group_id} is empty")
        for k in keep:
            if k not in photos:
                print(f"{group_id}: keeper {k} is not in this group's photos")

        names = []
        for p in photos:
            name = Path(p).name
            group_of[name] = group_id
            is_keep[name] = p in keep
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

    Return:
        dict - mapping group ID to fold number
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

    for g, names in groups.items():
        if len(names) == 1:
            singles.append(g)

    multi.sort()
    singles.sort()
    rand.shuffle(multi)
    rand.shuffle(singles)

    folds = {}
    for i, group_id in enumerate(multi + singles):
        folds[group_id] = i % n_folds

    return folds

def load_folds(groups: dict, path: Path = FOLDS_PATH, n_folds: int = N_FOLDS, seed: int = SEED) -> dict:
    """
    Load folds from saved file or save new folds if the path does not exist

    Args:
        groups: dict that maps group ID -> list of filenames
        path: Path that contains the saved folds
        n_folds: int that holds the number of folds
        seed: int that holds the random seed

    Return: 
        dict that maps group ID -> fold
    """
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

    Return:
        two sorted lists containing the names of all files in the training/test set
    """
    train, test = [], []
    for group_id, names in groups.items():
        if folds[group_id] == test_fold:
            test.extend(names)
        else:
            train.extend(names)

    return sorted(train), sorted(test)

def compute_features(paths: list) -> dict:
    """
    Compute sharpness and exposure scores for each image in paths

    Args:
        paths: list of paths to images in the dataset

    Return:
        a dict mapping file name to a dict containing its sharpness and exposure scores
    """
    features = {}
    for path in sorted(paths):
        image = cv2.imread(str(path))
        if image is None:
            print(f"Could not open image at path {path}")
            return None

        # convert image to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        scale = min(1.0, MAX_SIDE / max(height, width))

        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale)

        # compute sharpness
        var = cv2.Laplacian(gray, cv2.CV_64F).var()

        # compute exposure
        mean_term = 1.0 - abs(float(gray.mean()) - 128.0) / 128.0
        clipped_fraction = float(((gray < CLIP_LOW) | (gray > CLIP_HIGH)).mean())
        exp = mean_term * (1.0 - clipped_fraction)

        features[path.name] = {"sharpness": float(var), "exposure": exp}

    return features

def min_max(values: dict) -> dict:
    """Normalize values to range [0,1]

    If there is only one value, or all values are equal, nothing distinguishes the photos
    on this feature, so every photo gets 1.0 

    Args:
        values: dict mapping feature type (ex. sharpness) to its corresponding value

    Return: 
        a dict mapping features to the normalized value
    """
    low = min(values.values())
    high = max(values.values())
    diff = high - low

    if diff == 0:
        return {name: 1.0 for name in values}
    
    return {name: (value - low) / diff for name, value in values.items()}

def quality_scores(features: dict, groups: dict, sharpness_w: float=SHARPNESS_WEIGHT) -> dict:
    """
    Combine the normalized sharpness and exposure given sharpness weight to produce the overall quality score. 
    The score is relative to the rest of the images in the same group. 1 is the best quality and 0 is the worst.
    Any single-group images are scored 1.0

    Args:
        features: dict that maps filename to a dict containing sharpness and exposure
        groups: dict that maps group ID to a list of filenames in that group
        sharpness_w: float that holds the weight of sharpness in range [0, 1] (exposure weight = 1 - sharpness weight)
    
    Return:
        dict that maps filename to quality score in [0, 1]
    """
    scores = {}
    for names in groups.values():
        s = min_max({n: features[n]["sharpness"] for n in names})
        e = min_max({n: features[n]["exposure"] for n in names})

        for n in names:
            scores[n] = sharpness_w * s[n] + (1.0 - sharpness_w) * e[n]

    return scores

if __name__ == "__main__":
    paths = get_images(RAW_DIR)
    hashes = compute_hashes(paths)
    groups = group_images(hashes, 18)
    #true_groups, group_of, is_keep = load_labels()
    for g in groups:
        print(g)