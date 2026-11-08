from PIL import Image
import imagehash
from pathlib import Path

def compute_hash(path: Path):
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

    paths.sort()

    # compute the phash for each image path
    hashes = []
    for p in paths:
        phash = imagehash.phash(Image.open(p))
        hashes.append(phash)


def main():
    compute_hash(Path("data/raw"))

if __name__ == "__main__":
    main()