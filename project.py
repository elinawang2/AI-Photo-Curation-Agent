import random
from PIL import Image
import imagehash
from pathlib import Path
import json

SEED = 32
N_FOLDS = 5
EXTENSIONS = {".jpg", ".jpeg", ".png"}
RAW_DIR = Path("data/raw")
LABELS_PATH = Path("data/labels.json")
FOLDS_PATH = Path("data/folds.json")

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

if __name__ == "__main__":
    paths = get_images(RAW_DIR)
    hashes = compute_hashes(paths)
    groups = group_images(hashes, 18)
    #true_groups, group_of, is_keep = load_labels()
    for g in groups:
        print(g)