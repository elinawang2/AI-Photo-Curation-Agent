from PIL import Image
import imagehash
from pathlib import Path

THRESHOLD = 10

def compute_hash(path: Path) -> set:
    """
    This function computes loads the images from the data folder and computes the phash value for each

    Args:
        path: the path to the data/raw folder than contains the group folders
    """
    # load image paths from the folder path
    paths = []
    for p in path.rglob("*"):
        if p.is_file() and (p.suffix.lower() == ".jpeg" or p.suffix.lower() == ".jpg" or p.suffix.lower() == ".png"):
            paths.append(p)

    # compute the phash for each image path
    hashes = {}
    for p in paths.sort():
        phash = imagehash.phash(Image.open(p))
        hashes[p.name] = phash

    return hashes

def group_images(hashes) -> list:
    groups = []
    # compare hashes for every combination
    for name in sorted(hashes):
        h = hashes[name]
        # using representative clustering
        for g in groups:
            if h - g["rep"] <= THRESHOLD:       # h - g["rep"] is the hamming distance between current image and the rep of group g
                g["members"].append(name)
                break

        else:
            g.append({"rep": h, "members": [name]})

    return groups

def main() -> int:
    compute_hash(Path("data/raw"))

    return 0

if __name__ == "__main__":
    main()