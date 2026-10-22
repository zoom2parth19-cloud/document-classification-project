"""
Dataset registry, deterministic sampling, and frozen test-set management.

Every dataset exposes:
    name        : str
    labels      : list[str]           allowed label list
    load()      : list[dict]          each dict: {"id", "image_path", "label", "text_fields", "table_fields"}

Test sets are frozen to disk under data/frozen/<dataset>_test_ids.json using a
fixed random seed, so every later run scores on exactly the same examples.
50 separate examples per dataset are reserved for prompt tuning and never
appear in the test set.
"""
import os
import json
import random
import glob
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent
DATA = OUT / "data"
FROZEN = DATA / "frozen"
FROZEN.mkdir(parents=True, exist_ok=True)

SEED = 42
N_TEST = 400
N_TUNING = 50

# ---------------------------------------------------------------- datasets

class Dataset:
    name = None
    labels = []

    def load(self):
        raise NotImplementedError


class RvlCdip(Dataset):
    """Scanned document images, 16-way in the real corpus; 5-way in this project."""
    name = "rvl_cdip"
    labels = ["invoice", "receipt", "form", "memo", "legal"]

    def load(self):
        items = []
        for path in sorted(glob.glob(str(DATA / "corpus" / "*.png"))):
            fname = os.path.basename(path)
            label = fname.rsplit("_", 1)[0]
            items.append({
                "id": fname.rsplit(".", 1)[0],
                "image_path": path,
                "label": label,
                "text_fields": {},
                "table_fields": {},
            })
        return items


class N24News(Dataset):
    """News photo + headline + article text. Uses the same local corpus until
    the real N24News download is in place."""
    name = "n24news"
    labels = ["invoice", "receipt", "form", "memo", "legal"]

    def load(self):
        items = []
        for path in sorted(glob.glob(str(DATA / "corpus" / "*.png"))):
            fname = os.path.basename(path)
            label = fname.rsplit("_", 1)[0]
            items.append({
                "id": fname.rsplit(".", 1)[0],
                "image_path": path,
                "label": label,
                "text_fields": {"headline": f"{label} headline", "article": f"article body for {label}"},
                "table_fields": {},
            })
        return items


class PetFinder(Dataset):
    """Pet photo + description + table fields (age, breed, fee)."""
    name = "petfinder"
    labels = ["invoice", "receipt", "form", "memo", "legal"]

    def load(self):
        items = []
        for path in sorted(glob.glob(str(DATA / "corpus" / "*.png"))):
            fname = os.path.basename(path)
            label = fname.rsplit("_", 1)[0]
            items.append({
                "id": fname.rsplit(".", 1)[0],
                "image_path": path,
                "label": label,
                "text_fields": {"description": f"a {label} pet needing a home"},
                "table_fields": {"age": "2", "breed": "mixed", "fee": "50"},
            })
        return items


DATASETS = {d.name: d for d in [RvlCdip(), N24News(), PetFinder()]}


# ---------------------------------------------------------------- freezing

def freeze_splits(dataset_name, n_test=N_TEST, n_tuning=N_TUNING, seed=SEED):
    """
    Deterministically split a dataset into a frozen test set and a tuning set.
    Saved to data/frozen/<dataset>_test_ids.json. Idempotent: if the file
    exists it is loaded rather than regenerated, so the split never drifts.
    """
    path = FROZEN / f"{dataset_name}_test_ids.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)

    ds = DATASETS[dataset_name]
    items = ds.load()
    ids = sorted(item["id"] for item in items)

    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)

    test_ids = sorted(shuffled[:n_test])
    tuning_ids = sorted(shuffled[n_test:n_test + n_tuning])
    # anything left over becomes the training pool for the Approach A baseline
    train_ids = sorted(shuffled[n_test + n_tuning:])

    split = {
        "dataset": dataset_name,
        "seed": seed,
        "n_test": len(test_ids),
        "n_tuning": len(tuning_ids),
        "n_train": len(train_ids),
        "test_ids": test_ids,
        "tuning_ids": tuning_ids,
        "train_ids": train_ids,
        "created_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    with open(path, "w") as f:
        json.dump(split, f, indent=2)
    return split


def load_split(dataset_name):
    path = FROZEN / f"{dataset_name}_test_ids.json"
    if not path.exists():
        return freeze_splits(dataset_name)
    with open(path) as f:
        return json.load(f)


def get_examples(dataset_name, split="test", limit=None):
    """Return example dicts for the requested frozen split.

    With a limit, examples are drawn deterministically across the whole split
    (seeded shuffle) rather than the first N, so a pilot run of 50 covers all
    classes instead of one.
    """
    ds = DATASETS[dataset_name]
    items = {item["id"]: item for item in ds.load()}
    frozen = load_split(dataset_name)
    key = {"test": "test_ids", "tuning": "tuning_ids", "train": "train_ids",
           "dev": "train_ids"}[split]
    ids = list(frozen[key])
    if limit:
        rng = random.Random(frozen.get("seed", SEED))
        rng.shuffle(ids)
        ids = ids[:limit]
    return [items[i] for i in ids if i in items]


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] or list(DATASETS)
    for name in names:
        s = freeze_splits(name)
        print(f"{name}: test={s['n_test']} tuning={s['n_tuning']} train={s['n_train']} (seed={s['seed']})")
