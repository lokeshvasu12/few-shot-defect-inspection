"""
Pull a small train/test subset out of the big iron-ore conveyor zip
WITHOUT extracting all 5.8 GB.

Usage:
  python prepare_subset.py --zip path/to/dataset.zip --list
  python prepare_subset.py --folder path/to/extracted_folder --list     (if already extracted)
  python prepare_subset.py --zip path/to/dataset.zip --out data --train-n 10 --test-n 200

Result:
  data/train/normal/        few-shot training frames (normal only)
  data/test/normal/         normal frames for testing
  data/test/anomalous/      anomalous frames for testing

Normal frames are split by source video (parent folder) when possible, so the
test set does not contain near-duplicate frames of the training video.
"""
import argparse, os, zipfile, random
from collections import defaultdict

IMG = (".jpg", ".jpeg", ".png", ".bmp")

def spread(items, n):
    """n items evenly spaced across a sorted list."""
    items = sorted(items)
    if n >= len(items): return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip")
    ap.add_argument("--folder", help="use an already-extracted folder instead of a zip")
    ap.add_argument("--out", default="data")
    ap.add_argument("--folder-key", default="split-ds-normal-filtered",
                    help="text that identifies the normal/anomalous split folder (case-insensitive)")
    ap.add_argument("--train-n", type=int, default=10)
    ap.add_argument("--test-n", type=int, default=200)
    ap.add_argument("--list", action="store_true", help="only show the zip structure")
    a = ap.parse_args()

    if a.folder:
        root = a.folder
        names = []
        for dp, _, fs in os.walk(root):
            for f in fs:
                names.append(os.path.relpath(os.path.join(dp, f), root).replace(os.sep, "/"))
        opener = lambda n: open(os.path.join(root, n), "rb")
    elif a.zip:
        z = zipfile.ZipFile(a.zip)
        names = [n for n in z.namelist() if not n.endswith("/")]
        opener = lambda n: z.open(n)
    else:
        raise SystemExit("Give --zip or --folder")

    if a.list:
        tops = defaultdict(int)
        for n in names:
            parts = n.split("/")
            tops["/".join(parts[:3])] += 1
        for k, v in sorted(tops.items()):
            print(f"{v:8d}  {k}")
        return

    key = a.folder_key.lower()
    imgs = [n for n in names if n.lower().endswith(IMG) and key in n.lower()]
    if not imgs:
        raise SystemExit(f"No images found with '{a.folder_key}' in their path. Run with --list to see the structure.")

    normal = defaultdict(list); anomal = []
    for n in imgs:
        low = n.lower()
        if "anomal" in low: anomal.append(n)
        elif "normal" in low: normal["/".join(n.split("/")[:-1])].append(n)
    if not normal or not anomal:
        raise SystemExit("Could not find both 'normal' and 'anomal...' folders. Run with --list and adjust --folder-key.")

    allnormal = [f for g in normal.values() for f in g]
    has_train = [f for f in allnormal if "/train/" in f.lower()]
    has_test  = [f for f in allnormal if "/test/" in f.lower()]
    if has_train and has_test:
        train_pool, test_pool = has_train, has_test
        split_mode = "dataset's own train/test split"
    else:
        groups = sorted(normal)
        if len(groups) >= 2:
            train_pool = [f for g in groups[::2] for f in normal[g]]
            test_pool  = [f for g in groups[1::2] for f in normal[g]]
            split_mode = "by source folder (video)"
        else:
            allf = sorted(normal[groups[0]])
            half = len(allf) // 2
            train_pool, test_pool = allf[:half], allf[half:]
            split_mode = "first half / second half (only one source folder)"

    train = spread(train_pool, a.train_n)
    test_n = spread(test_pool, a.test_n)
    test_a = spread(anomal, a.test_n)

    for sub, files in (("train/normal", train), ("test/normal", test_n), ("test/anomalous", test_a)):
        d = os.path.join(a.out, sub); os.makedirs(d, exist_ok=True)
        for i, f in enumerate(files):
            ext = os.path.splitext(f)[1]
            with opener(f) as src, open(os.path.join(d, f"{i:04d}{ext}"), "wb") as dst:
                dst.write(src.read())
    print(f"Normal split mode: {split_mode}")
    print(f"train/normal: {len(train)}   test/normal: {len(test_n)}   test/anomalous: {len(test_a)}")

if __name__ == "__main__":
    main()
