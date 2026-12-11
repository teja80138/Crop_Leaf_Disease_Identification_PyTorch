import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from config import DATA_DIR, OUTPUT_DIR, SEED, SOURCE_DIR


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def locate_variant_root(source, variant):
    source = source.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {source}")
    if source.name.lower() == variant.lower():
        return source

    candidate = source / variant
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError(
        f"Could not locate the '{variant}' variant under {source}. "
        "Pass the directory containing the variant folders or the variant folder itself."
    )


def discover_classes(variant_root):
    classes = sorted(
        path.name for path in variant_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not classes:
        raise RuntimeError(f"No class folders found in {variant_root}.")
    return classes


def unique_images(folder):
    found, hashes, unreadable = [], set(), []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VALID_EXTENSIONS:
            continue
        try:
            with Image.open(path) as image:
                image.verify()
            digest = file_hash(path)
            if digest not in hashes:
                hashes.add(digest)
                found.append(path)
        except (UnidentifiedImageError, OSError):
            unreadable.append(str(path))
    return found, unreadable


def split_paths(paths, test_fraction, val_fraction, rng):
    rng.shuffle(paths)
    test_n = max(1, round(len(paths) * test_fraction))
    val_n = max(1, round(len(paths) * val_fraction))
    if test_n + val_n >= len(paths):
        test_n = max(1, (len(paths) - 1) // 2)
        val_n = max(1, len(paths) - test_n - 1)

    test = paths[:test_n]
    val = paths[test_n:test_n + val_n]
    train = paths[test_n + val_n:]
    return {"train": train, "val": val, "test": test}


def main():
    parser = argparse.ArgumentParser(
        description="Create deterministic train/validation/test splits from PlantVillage."
    )
    parser.add_argument("--source", type=Path, default=SOURCE_DIR)
    parser.add_argument("--variant", default="color")
    parser.add_argument("--limit-per-class", type=int, default=None)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not 0 < args.test_fraction < 1 or not 0 < args.val_fraction < 1:
        raise SystemExit("--test-fraction and --val-fraction must be between 0 and 1.")
    if args.test_fraction + args.val_fraction >= 1:
        raise SystemExit("Validation and test fractions must add up to less than 1.")
    if args.limit_per_class is not None and args.limit_per_class < 3:
        raise SystemExit("--limit-per-class must be at least 3.")

    variant_root = locate_variant_root(args.source, args.variant)
    class_names = discover_classes(variant_root)
    rng = random.Random(args.seed)
    report = {
        "source": str(variant_root),
        "variant": args.variant,
        "seed": args.seed,
        "classes": {},
    }

    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    for split in ("train", "val", "test"):
        for class_name in class_names:
            (DATA_DIR / split / class_name).mkdir(parents=True, exist_ok=True)

    print(f"Preparing {len(class_names)} classes from {variant_root}")
    for class_name in class_names:
        paths, unreadable = unique_images(variant_root / class_name)
        if len(paths) < 3:
            raise SystemExit(
                f"Need at least 3 readable unique images in "
                f"{variant_root / class_name}."
            )
        if args.limit_per_class:
            paths = paths[:args.limit_per_class]

        splits = split_paths(
            paths, args.test_fraction, args.val_fraction, rng
        )
        for split, selected in splits.items():
            destination_dir = DATA_DIR / split / class_name
            for index, source_path in enumerate(selected, 1):
                destination = destination_dir / f"{class_name}_{index:05d}{source_path.suffix.lower()}"
                shutil.copy2(source_path, destination)

        report["classes"][class_name] = {
            "selected_unique_images": len(paths),
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
            "unreadable_files": unreadable,
        }
        print(
            f"{class_name}: train={len(splits['train'])}, "
            f"val={len(splits['val'])}, test={len(splits['test'])}"
        )

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "dataset_report.json").write_text(
        json.dumps(report, indent=2)
    )
    print(f"Prepared dataset at {DATA_DIR}")


if __name__ == "__main__":
    main()
