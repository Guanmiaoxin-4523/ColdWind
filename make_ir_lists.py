#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate UniRestore IR .list files for nested dataset structure like:

dataset/
  train/
    Snow/
      LQ/...
      GT/...
    Rain/
      LQ/...
      GT/...
  val/
    Snow/
      LQ/...
      GT/...
  test_LQ/  (optional)  <-- only LQ
  test_HQ/  (optional)  <-- only HQ

Each output line: <lq_path> <hq_path> <label>
- If HQ-only test:  "None <hq_path> 0"
- If LQ-only test:  "<lq_path> None 0"

Matching rule for paired sets:
- Pair by relative path under each task's LQ folder, e.g.
  train/Snow/LQ/0001.png  <->  train/Snow/GT/0001.png
"""

import argparse
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(root: Path):
    return sorted([p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS])


def find_task_pairs(split_root: Path, lq_name="LQ", gt_name="GT"):
    """
    Find all task folders under split_root that contain LQ and GT (or HQ).
    Return list of tuples: (task_name, lq_dir, gt_dir)
    """
    pairs = []
    if not split_root.exists():
        raise ValueError(f"Split root not found: {split_root}")

    for task_dir in sorted([p for p in split_root.iterdir() if p.is_dir()]):
        lq_dir = task_dir / lq_name
        gt_dir = task_dir / gt_name
        if lq_dir.exists() and gt_dir.exists():
            pairs.append((task_dir.name, lq_dir, gt_dir))
            continue

        # fallback: some datasets use HQ instead of GT
        gt_dir2 = task_dir / "HQ"
        if lq_dir.exists() and gt_dir2.exists():
            pairs.append((task_dir.name, lq_dir, gt_dir2))

    if not pairs:
        raise ValueError(
            f"No task folders found under {split_root}. "
            f"Expected structure: {split_root}/<TaskName>/{lq_name} and {split_root}/<TaskName>/{gt_name or 'HQ'}"
        )
    return pairs


def build_split_pair_list(split_root: Path, out_path: Path, lq_name="LQ", gt_name="GT"):
    task_pairs = find_task_pairs(split_root, lq_name=lq_name, gt_name=gt_name)

    all_lines = []
    total = 0

    for task_name, lq_dir, gt_dir in task_pairs:
        lq_files = list_images(lq_dir)
        if not lq_files:
            print(f"[WARN] empty LQ folder: {lq_dir}, skip")
            continue

        # map relpath under LQ -> absolute path
        lq_map = {p.relative_to(lq_dir).as_posix(): p for p in lq_files}

        missing = []
        for rel, lq_p in lq_map.items():
            gt_p = gt_dir / rel
            if not gt_p.exists():
                missing.append(f"{task_name}/{rel}")
                continue
            all_lines.append(f"{lq_p.resolve()} {gt_p.resolve()} 0\n")
            total += 1

        if missing:
            print(f"[WARN] {task_name}: missing {len(missing)} GT files. Examples: {missing[:5]}")

    if total == 0:
        raise ValueError(f"No valid pairs found under {split_root}. Please check folder names and file matching.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(all_lines), encoding="utf-8")
    print(f"[OK] wrote {out_path} ({total} pairs from {split_root})")


def build_hq_only_list(hq_dir: Path, out_path: Path):
    hq_files = list_images(hq_dir)
    if not hq_files:
        raise ValueError(f"No images found in HQ-only dir: {hq_dir}")
    lines = [f"None {p.resolve()} 0\n" for p in hq_files]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"[OK] wrote {out_path} ({len(lines)} hq-only)")


def build_lq_only_list(lq_dir: Path, out_path: Path):
    lq_files = list_images(lq_dir)
    if not lq_files:
        raise ValueError(f"No images found in LQ-only dir: {lq_dir}")
    lines = [f"{p.resolve()} None 0\n" for p in lq_files]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(lines), encoding="utf-8")
    print(f"[OK] wrote {out_path} ({len(lines)} lq-only)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, required=True, help="Root folder containing train/val/(test_*)")
    ap.add_argument("--out-dir", type=Path, default=Path("./dataset/PIR/MYDATA"), help="Output dir for *.list")

    # names inside each task folder
    ap.add_argument("--lq-name", type=str, default="LQ")
    ap.add_argument("--gt-name", type=str, default="GT")

    # test options (either HQ-only or LQ-only)
    ap.add_argument("--test-hq", type=Path, default=None, help="HQ-only test directory (optional)")
    ap.add_argument("--test-lq", type=Path, default=None, help="LQ-only test directory (optional)")

    args = ap.parse_args()

    train_root = args.dataset_root / "train"
    val_root = args.dataset_root / "val"

    build_split_pair_list(train_root, args.out_dir / "train.list", lq_name=args.lq_name, gt_name=args.gt_name)
    build_split_pair_list(val_root, args.out_dir / "val.list", lq_name=args.lq_name, gt_name=args.gt_name)

    # test: prefer explicit args; otherwise try auto-detect under dataset-root
    if args.test_hq is not None:
        build_hq_only_list(args.test_hq, args.out_dir / "test.list")
    elif args.test_lq is not None:
        build_lq_only_list(args.test_lq, args.out_dir / "test.list")
    else:
        # auto-detect common names
        cand_hq = args.dataset_root / "test_HQ"
        cand_lq = args.dataset_root / "test_LQ"
        if cand_hq.exists():
            build_hq_only_list(cand_hq, args.out_dir / "test.list")
        elif cand_lq.exists():
            build_lq_only_list(cand_lq, args.out_dir / "test.list")
        else:
            print("[INFO] No test directory provided/found. Skipping test.list.")


if __name__ == "__main__":
    main()