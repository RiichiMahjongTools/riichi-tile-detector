from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


CANONICAL_CLASSES = [
    "0m",
    "0p",
    "0s",
    "1m",
    "1p",
    "1s",
    "1z",
    "2m",
    "2p",
    "2s",
    "2z",
    "3m",
    "3p",
    "3s",
    "3z",
    "4m",
    "4p",
    "4s",
    "4z",
    "5m",
    "5p",
    "5s",
    "5z",
    "6m",
    "6p",
    "6s",
    "6z",
    "7m",
    "7p",
    "7s",
    "7z",
    "8m",
    "8p",
    "8s",
    "9m",
    "9p",
    "9s",
]
CLASS_TO_ID = {name: index for index, name in enumerate(CANONICAL_CLASSES)}
DROP_LABELS = {
    "",
    "0",
    "0z",
    "back",
    "background",
    "blank",
    "face_down",
    "facedown",
    "other",
    "tile",
    "tiles",
    "unknown",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class Record:
    source_dataset: str
    source_split: str
    group_key: str
    image_path: Path
    image_hash: str
    label_lines: list[str]
    output_stem: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge Roboflow YOLO datasets into the fixed 37-class riichi schema."
    )
    parser.add_argument("--raw-root", default="datasets/raw", type=Path)
    parser.add_argument("--output", default="datasets/merged-riichi-37", type=Path)
    parser.add_argument("--sample-count", default=50, type=int)
    parser.add_argument("--seed", default=1337, type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--auto-resplit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resplit 80/15/5 if the preserved validation split is too small.",
    )
    parser.add_argument("--min-val-ratio", default=0.10, type=float)
    parser.add_argument("--min-val-images", default=20, type=int)
    parser.add_argument(
        "--keep-empty",
        action="store_true",
        help="Keep images whose labels were fully filtered out.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return data


def normalize_name(name: object) -> str:
    text = str(name).strip().lower()
    text = text.replace("\\", "/")
    text = text.replace("aka dora", "aka")
    text = re.sub(r"[\s_./]+", "-", text)
    text = re.sub(r"-+", "-", text)
    return text.strip("-")


def suit_token_to_suffix(token: str) -> str | None:
    token = token.lower()
    if token in {"m", "man", "mans", "manzu", "wan", "wans", "character", "characters", "char", "chars", "crak", "craks"}:
        return "m"
    if token in {"p", "pin", "pins", "pinzu", "dot", "dots", "circle", "circles", "tong", "t", "筒"}:
        return "p"
    if token in {"s", "sou", "souzu", "bamboo", "bamboos", "bam", "bams", "stick", "sticks", "b"}:
        return "s"
    if token in {"z", "honor", "honors", "wind", "winds", "dragon", "dragons"}:
        return "z"
    return None


def canonical_label(name: object) -> str | None:
    raw = str(name).strip()
    compact_raw = re.sub(r"[\s_\-./]+", "", raw.lower())
    norm = normalize_name(raw)

    if compact_raw in CLASS_TO_ID:
        return compact_raw
    if norm in DROP_LABELS or compact_raw in DROP_LABELS:
        return None

    honor_aliases = {
        "east": "1z",
        "ton": "1z",
        "dong": "1z",
        "south": "2z",
        "nan": "2z",
        "west": "3z",
        "sha": "3z",
        "xi": "3z",
        "north": "4z",
        "pei": "4z",
        "bei": "4z",
        "white": "5z",
        "haku": "5z",
        "green": "6z",
        "hatsu": "6z",
        "fa": "6z",
        "red": "7z",
        "chun": "7z",
        "zhong": "7z",
    }
    if norm in honor_aliases:
        return honor_aliases[norm]

    # Common already-normalized but reversed labels, e.g. m1, t5, z7.
    match = re.fullmatch(r"([mpszbt])([0-9])", compact_raw)
    if match:
        suit = suit_token_to_suffix(match.group(1))
        digit = match.group(2)
        if suit == "t":
            suit = "p"
        label = f"{digit}{suit}"
        return label if label in CLASS_TO_ID else None

    # Red-five aliases such as red-5-man, aka5p, 5m-red, 5mr.
    redish = any(token in norm for token in ("aka", "red", "dora"))
    match = re.search(r"([mpsbt]|manzu|man|wan|pinzu|pin|dot|circle|souzu|sou|bam|bamboo)[- ]*5", norm)
    if not match:
        match = re.search(r"5[- ]*([mpsbt]|manzu|man|wan|pinzu|pin|dot|circle|souzu|sou|bam|bamboo)", norm)
    if match:
        suit = suit_token_to_suffix(match.group(1))
        if suit == "t":
            suit = "p"
        digit = "0" if redish else "5"
        label = f"{digit}{suit}"
        return label if label in CLASS_TO_ID else None

    # Verbose labels such as one-man are uncommon, but numeric verbose labels are common.
    tokens = re.split(r"[- ]+", norm)
    digit = next((token for token in tokens if token.isdigit()), None)
    if digit:
        suit = next((suit_token_to_suffix(token) for token in tokens if suit_token_to_suffix(token)), None)
        if suit:
            label = f"{digit}{suit}"
            return label if label in CLASS_TO_ID else None

    return None


def read_names(data: dict, yaml_path: Path) -> list[str]:
    names = data.get("names")
    if isinstance(names, dict):
        return [str(names[index]) for index in sorted(names, key=lambda value: int(value))]
    if isinstance(names, list):
        return [str(name) for name in names]
    raise ValueError(f"{yaml_path}: missing or unsupported names list")


def resolve_split_path(data: dict, yaml_path: Path, split: str) -> Path | None:
    key = "val" if split == "val" else split
    raw = data.get(key)
    if raw is None and split == "val":
        raw = data.get("valid")
    if raw is None:
        return None
    path = Path(str(raw))
    if not path.is_absolute():
        base = Path(str(data.get("path", ".")))
        if not base.is_absolute():
            base = yaml_path.parent / base
        path = base / path
    path = path.resolve()
    if path.exists():
        return path

    # Roboflow exports often write ../train/images even when train/ is beside data.yaml.
    raw_text = str(raw).replace("\\", "/")
    while raw_text.startswith("../"):
        raw_text = raw_text[3:]
    candidates = [yaml_path.parent / raw_text]
    if split == "val":
        candidates.append(yaml_path.parent / "valid" / "images")
    else:
        candidates.append(yaml_path.parent / split / "images")
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.exists():
            return candidate
    return path


def label_path_for(image_path: Path, image_root: Path) -> Path:
    parts = list(image_path.relative_to(image_root).parts)
    label_root = Path(str(image_root).replace(f"{os.sep}images", f"{os.sep}labels"))
    return (label_root / Path(*parts)).with_suffix(".txt")


def image_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_group_stem(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"_(jpg|jpeg|png|bmp|webp)\.rf\.[0-9a-f]+$", "", stem, flags=re.I)
    stem = re.sub(r"\.rf\.[0-9a-f]+$", "", stem, flags=re.I)
    stem = re.sub(r"_(jpg|jpeg|png|bmp|webp)$", "", stem, flags=re.I)
    stem = re.sub(r"[-_](aug|rotate|rotated|flip|flipped|blur|noise|bright|dark)\d*$", "", stem, flags=re.I)
    return stem.lower()


def iter_images(image_root: Path) -> Iterable[Path]:
    if not image_root.exists():
        return []
    return (
        path
        for path in sorted(image_root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_label_file(
    label_path: Path,
    id_map: dict[int, int],
    stats: Counter,
) -> list[str]:
    mapped_lines: list[str] = []
    seen_lines: set[str] = set()
    if not label_path.exists():
        stats["missing_label_file"] += 1
        return mapped_lines

    for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 5:
            stats["malformed_label_line"] += 1
            continue
        try:
            old_id = int(float(parts[0]))
            coords = [float(value) for value in parts[1:5]]
        except ValueError:
            stats["malformed_label_line"] += 1
            continue
        if old_id not in id_map:
            stats["dropped_box"] += 1
            continue
        if any(value < -0.001 or value > 1.001 for value in coords):
            stats["out_of_range_bbox"] += 1
            continue
        new_id = id_map[old_id]
        mapped_line = f"{new_id} {' '.join(f'{value:.6f}' for value in coords)}"
        if mapped_line in seen_lines:
            stats["duplicate_label_line"] += 1
            continue
        seen_lines.add(mapped_line)
        mapped_lines.append(mapped_line)
    return mapped_lines


def discover_datasets(raw_root: Path) -> list[Path]:
    candidates = []
    for child in sorted(raw_root.iterdir()):
        if child.is_dir() and list(child.rglob("data.yaml")):
            candidates.append(child)
    if not candidates:
        raise FileNotFoundError(f"No data.yaml files found under {raw_root}")
    return candidates


def collect_records(args: argparse.Namespace) -> tuple[list[Record], dict]:
    records: list[Record] = []
    seen_hashes: dict[str, Record] = {}
    report = {
        "datasets": {},
        "stats": Counter(),
        "duplicates": [],
        "canonical_classes": CANONICAL_CLASSES,
    }

    for dataset_dir in discover_datasets(args.raw_root):
        yaml_path = next(dataset_dir.rglob("data.yaml"))
        data = load_yaml(yaml_path)
        names = read_names(data, yaml_path)
        id_map: dict[int, int] = {}
        dropped_names: list[str] = []
        for old_id, name in enumerate(names):
            canonical = canonical_label(name)
            if canonical is None:
                dropped_names.append(str(name))
                continue
            id_map[old_id] = CLASS_TO_ID[canonical]

        dataset_stats: Counter = Counter()
        dataset_records = 0
        report["datasets"][dataset_dir.name] = {
            "data_yaml": str(yaml_path),
            "source_names": names,
            "mapped_classes": {
                str(old_id): CANONICAL_CLASSES[new_id] for old_id, new_id in id_map.items()
            },
            "dropped_names": dropped_names,
            "splits": {},
        }

        for split in ("train", "val", "test"):
            image_root = resolve_split_path(data, yaml_path, split)
            if image_root is None:
                continue
            split_images = list(iter_images(image_root))
            report["datasets"][dataset_dir.name]["splits"][split] = {
                "image_root": str(image_root),
                "images_seen": len(split_images),
            }
            for image_path in tqdm(split_images, desc=f"{dataset_dir.name}:{split}"):
                label_path = label_path_for(image_path, image_root)
                label_lines = parse_label_file(label_path, id_map, dataset_stats)
                if not label_lines and not args.keep_empty:
                    dataset_stats["empty_after_filter"] += 1
                    continue
                digest = image_hash(image_path)
                if digest in seen_hashes:
                    dataset_stats["duplicate_image"] += 1
                    previous = seen_hashes[digest]
                    report["duplicates"].append(
                        {
                            "duplicate": str(image_path),
                            "kept": str(previous.image_path),
                            "hash": digest,
                        }
                    )
                    continue

                output_stem = (
                    f"{dataset_dir.name}_{split}_{image_path.stem}_{digest[:10]}"
                )
                record = Record(
                    source_dataset=dataset_dir.name,
                    source_split=split,
                    group_key=f"{dataset_dir.name}:{normalize_group_stem(image_path)}",
                    image_path=image_path,
                    image_hash=digest,
                    label_lines=label_lines,
                    output_stem=output_stem,
                )
                seen_hashes[digest] = record
                records.append(record)
                dataset_records += 1

        report["datasets"][dataset_dir.name]["records_kept"] = dataset_records
        report["datasets"][dataset_dir.name]["stats"] = dict(dataset_stats)
        report["stats"].update(dataset_stats)

    report["stats"] = dict(report["stats"])
    return records, report


def decide_splits(records: list[Record], args: argparse.Namespace) -> dict[str, str]:
    preserved = {record.image_hash: record.source_split for record in records}
    counts = Counter(preserved.values())
    total = len(records)
    val_count = counts.get("val", 0)
    should_resplit = (
        args.auto_resplit
        and total > 0
        and (val_count < args.min_val_images or val_count / total < args.min_val_ratio)
    )
    if not should_resplit:
        return preserved

    groups: dict[str, list[Record]] = defaultdict(list)
    for record in records:
        groups[record.group_key].append(record)

    keys = sorted(groups)
    random.Random(args.seed).shuffle(keys)
    train_target = int(total * 0.80)
    val_target = int(total * 0.15)
    assignments: dict[str, str] = {}
    split_counts = Counter()

    for key in keys:
        group = groups[key]
        if split_counts["train"] + len(group) <= train_target:
            split = "train"
        elif split_counts["val"] + len(group) <= val_target:
            split = "val"
        else:
            split = "test"
        for record in group:
            assignments[record.image_hash] = split
        split_counts[split] += len(group)
    return assignments


def write_dataset(
    records: list[Record],
    split_assignments: dict[str, str],
    output: Path,
) -> dict:
    class_counts = Counter()
    split_counts = Counter()
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    for record in tqdm(records, desc="write merged dataset"):
        split = split_assignments[record.image_hash]
        image_dest = output / "images" / split / f"{record.output_stem}{record.image_path.suffix.lower()}"
        label_dest = output / "labels" / split / f"{record.output_stem}.txt"
        shutil.copy2(record.image_path, image_dest)
        label_dest.write_text("\n".join(record.label_lines) + "\n", encoding="utf-8")
        split_counts[split] += 1
        for line in record.label_lines:
            class_counts[int(line.split()[0])] += 1

    data_yaml = {
        "path": str(output.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CANONICAL_CLASSES),
        "names": CANONICAL_CLASSES,
    }
    with (output / "data.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(data_yaml, file, sort_keys=False, allow_unicode=False)

    with (output / "class_counts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "class", "boxes"])
        for class_id, class_name in enumerate(CANONICAL_CLASSES):
            writer.writerow([class_id, class_name, class_counts[class_id]])

    return {
        "split_counts": dict(split_counts),
        "class_counts": {CANONICAL_CLASSES[index]: class_counts[index] for index in range(37)},
    }


def validate_dataset(output: Path) -> None:
    data = load_yaml(output / "data.yaml")
    if int(data.get("nc", -1)) != 37:
        raise RuntimeError("Merged data.yaml does not declare nc: 37")

    max_id = -1
    bad_lines: list[str] = []
    for label_path in sorted((output / "labels").rglob("*.txt")):
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            class_id = int(float(line.split()[0]))
            max_id = max(max_id, class_id)
            if class_id > 36 or class_id < 0:
                bad_lines.append(f"{label_path}:{line_number}:{line}")
    if bad_lines:
        raise RuntimeError("Found out-of-range label ids:\n" + "\n".join(bad_lines[:20]))
    print(f"[validate] nc=37 max_label_id={max_id}")


def draw_samples(output: Path, sample_count: int, seed: int) -> None:
    image_paths = sorted((output / "images").rglob("*"))
    image_paths = [path for path in image_paths if path.suffix.lower() in IMAGE_EXTENSIONS]
    if not image_paths:
        return
    sample_paths = random.Random(seed).sample(image_paths, min(sample_count, len(image_paths)))
    sample_dir = output / "sample_visualizations"
    sample_dir.mkdir(parents=True, exist_ok=True)

    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for index, image_path in enumerate(tqdm(sample_paths, desc="draw samples"), 1):
        split = image_path.parent.name
        label_path = output / "labels" / split / f"{image_path.stem}.txt"
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        draw = ImageDraw.Draw(image)
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                class_id_text, x_text, y_text, w_text, h_text = line.split()[:5]
                class_id = int(class_id_text)
                x, y, box_w, box_h = map(float, (x_text, y_text, w_text, h_text))
                x1 = (x - box_w / 2) * width
                y1 = (y - box_h / 2) * height
                x2 = (x + box_w / 2) * width
                y2 = (y + box_h / 2) * height
                color = (255, 80, 40) if CANONICAL_CLASSES[class_id].startswith("0") else (40, 180, 255)
                draw.rectangle([x1, y1, x2, y2], outline=color, width=max(2, width // 400))
                draw.text((x1 + 2, max(0, y1 - 16)), CANONICAL_CLASSES[class_id], fill=color, font=font)
        image.save(sample_dir / f"{index:03d}_{split}_{image_path.name}", quality=92)


def main() -> None:
    args = parse_args()
    if args.output.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.output} already exists; pass --overwrite to rebuild it.")
        shutil.rmtree(args.output)

    records, report = collect_records(args)
    if not records:
        raise RuntimeError("No usable records were collected from the raw datasets.")

    split_assignments = decide_splits(records, args)
    output_stats = write_dataset(records, split_assignments, args.output)
    report.update(output_stats)
    report["total_images"] = len(records)
    report["resplit_used"] = any(
        split_assignments[record.image_hash] != record.source_split for record in records
    )

    validate_dataset(args.output)
    draw_samples(args.output, args.sample_count, args.seed)

    with (args.output / "merge_report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=True)

    red_counts = {name: output_stats["class_counts"][name] for name in ("0m", "0p", "0s")}
    print(f"[done] images={len(records)} splits={output_stats['split_counts']}")
    print(f"[done] red-five box counts={red_counts}")
    print(f"[done] wrote {args.output / 'data.yaml'}")


if __name__ == "__main__":
    main()
