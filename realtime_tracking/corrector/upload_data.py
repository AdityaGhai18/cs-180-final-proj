"""Upload only DAVIS 2017 train videos and split lists to an existing Modal volume."""
import argparse
from pathlib import Path

import modal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="extracted DAVIS directory")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    split_dir = root / "ImageSets/2017"
    train_path, val_path = split_dir / "train.txt", split_dir / "val.txt"
    train = train_path.read_text().split()
    val = val_path.read_text().split()
    if not train or not val or set(train) & set(val) or len(train) != len(set(train)):
        raise ValueError("Invalid or overlapping official DAVIS splits")
    for video in train:
        for kind in ("JPEGImages", "Annotations"):
            path = root / kind / "480p" / video
            if not path.is_dir():
                raise FileNotFoundError(path)
    print(f"Uploading {len(train)} training video folders and official split lists. Validation videos are not uploaded.", flush=True)
    volume = modal.Volume.from_name("davis-corrector-data", create_if_missing=False)
    # force=False refuses to overwrite existing remote files.
    with volume.batch_upload(force=False) as batch:
        batch.put_file(train_path, "/DAVIS/ImageSets/2017/train.txt")
        batch.put_file(val_path, "/DAVIS/ImageSets/2017/val.txt")
        for video in train:
            for kind in ("JPEGImages", "Annotations"):
                batch.put_directory(root / kind / "480p" / video, f"/DAVIS/{kind}/480p/{video}")
    print("Upload finished.", flush=True)


if __name__ == "__main__":
    main()
