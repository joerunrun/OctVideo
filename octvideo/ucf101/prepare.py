#!/usr/bin/env python3
"""Prepare an uploaded UCF101 ZIP archive for OctVideo training."""

from __future__ import annotations

import argparse
import stat
import zipfile
from pathlib import Path


EXPECTED_CLASS_COUNT = 101
EXPECTED_VIDEO_COUNT = 13320
EXPECTED_SPLIT_COUNTS = {
    1: (9537, 3783),
    2: (9586, 3734),
    3: (9624, 3696),
}


def _find_archive(source_dir: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        candidate = source_dir / name
        if candidate.is_file():
            return candidate
    expected = ", ".join(names)
    raise FileNotFoundError(f"none of the expected archives exist in {source_dir}: {expected}")


def _safe_extract_zip(archive: Path, output_root: Path) -> None:
    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (output_root / member.filename).resolve()
            if target != output_root and output_root not in target.parents:
                raise RuntimeError(f"unsafe path in {archive}: {member.filename!r}")
            unix_mode = member.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise RuntimeError(f"symbolic link is not allowed in {archive}: {member.filename!r}")
        print(f"extracting: {archive}", flush=True)
        handle.extractall(output_root)


def _read_nonempty_lines(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"missing UCF101 split file: {path}")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_class_map(split_root: Path) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for line in _read_nonempty_lines(split_root / "classInd.txt"):
        one_based, class_name = line.split(maxsplit=1)
        label = int(one_based) - 1
        if class_name in mapping:
            raise RuntimeError(f"duplicate UCF101 class in classInd.txt: {class_name}")
        mapping[class_name] = label
    if len(mapping) != EXPECTED_CLASS_COUNT or sorted(mapping.values()) != list(range(EXPECTED_CLASS_COUNT)):
        raise RuntimeError(
            f"expected {EXPECTED_CLASS_COUNT} contiguous zero-based classes, got {len(mapping)}"
        )
    return mapping


def _verify_videos(video_root: Path, class_names: set[str]) -> None:
    if not video_root.is_dir():
        raise FileNotFoundError(f"UCF101 video directory does not exist: {video_root}")
    disk_classes = {path.name for path in video_root.iterdir() if path.is_dir()}
    if disk_classes != class_names:
        missing = sorted(class_names - disk_classes)
        extra = sorted(disk_classes - class_names)
        raise RuntimeError(f"UCF101 class directories mismatch: missing={missing}, extra={extra}")
    count = sum(1 for _ in video_root.rglob("*.avi"))
    if count != EXPECTED_VIDEO_COUNT:
        raise RuntimeError(f"expected {EXPECTED_VIDEO_COUNT} AVI files, found {count} in {video_root}")
    print(f"verified {count} videos across {len(disk_classes)} classes", flush=True)


def _write_annotations(output_root: Path) -> None:
    video_root = output_root / "UCF-101"
    split_root = output_root / "ucfTrainTestlist"
    annotation_root = output_root / "annotations"
    annotation_root.mkdir(parents=True, exist_ok=True)
    class_to_label = _read_class_map(split_root)
    _verify_videos(video_root, set(class_to_label))

    for split, expected_counts in EXPECTED_SPLIT_COUNTS.items():
        train_lines: list[str] = []
        val_lines: list[str] = []
        for line in _read_nonempty_lines(split_root / f"trainlist{split:02d}.txt"):
            relative_path, official_label = line.rsplit(maxsplit=1)
            class_name = Path(relative_path).parts[0]
            label = class_to_label[class_name]
            if int(official_label) - 1 != label:
                raise RuntimeError(f"label mismatch in train split {split}: {line!r}")
            train_lines.append(f"{relative_path} {label}")
        for relative_path in _read_nonempty_lines(split_root / f"testlist{split:02d}.txt"):
            class_name = Path(relative_path).parts[0]
            val_lines.append(f"{relative_path} {class_to_label[class_name]}")

        actual_counts = (len(train_lines), len(val_lines))
        if actual_counts != expected_counts:
            raise RuntimeError(
                f"split {split} count mismatch: expected {expected_counts}, got {actual_counts}"
            )
        for line in train_lines + val_lines:
            relative_path = line.rsplit(maxsplit=1)[0]
            if not (video_root / relative_path).is_file():
                raise FileNotFoundError(f"split {split} references missing video: {relative_path}")

        (annotation_root / f"train_split{split}.txt").write_text(
            "\n".join(train_lines) + "\n", encoding="utf-8"
        )
        (annotation_root / f"val_split{split}.txt").write_text(
            "\n".join(val_lines) + "\n", encoding="utf-8"
        )
        print(f"split {split}: train={len(train_lines)}, val={len(val_lines)}", flush=True)


def prepare_ucf101(source_dir: Path, output_root: Path) -> None:
    source_dir = source_dir.expanduser().resolve()
    output_root = output_root.expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"source directory does not exist: {source_dir}")
    output_root.mkdir(parents=True, exist_ok=True)

    video_root = output_root / "UCF-101"
    existing_count = sum(1 for _ in video_root.rglob("*.avi")) if video_root.is_dir() else 0
    if existing_count != EXPECTED_VIDEO_COUNT:
        video_archive = _find_archive(source_dir, ("UCF-101.zip", "UCF101.zip"))
        _safe_extract_zip(video_archive, output_root)
    else:
        print(f"video tree already extracted: {video_root}", flush=True)

    split_root = output_root / "ucfTrainTestlist"
    required_splits = [split_root / "classInd.txt"] + [
        split_root / f"{kind}list{split:02d}.txt"
        for split in (1, 2, 3)
        for kind in ("train", "test")
    ]
    if not all(path.is_file() for path in required_splits):
        split_archive = _find_archive(
            source_dir, ("UCF101TrainTestSplits-RecognitionTask.zip",)
        )
        _safe_extract_zip(split_archive, output_root)
    else:
        print(f"recognition splits already extracted: {split_root}", flush=True)

    _write_annotations(output_root)
    print(f"UCF101 is ready: {output_root}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    prepare_ucf101(args.source_dir, args.output_root)


if __name__ == "__main__":
    main()
