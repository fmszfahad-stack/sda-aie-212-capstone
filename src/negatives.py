"""Prepare and verify an independent, visually reviewed clean-road test collection."""
import hashlib
import shutil
import tempfile
from pathlib import Path

from src.data import IMAGE_EXTENSIONS, augmentation_hashes, difference_hash, load_rgb, read_csv, sha256, write_csv


def prepare_negative_set(candidates, review_csv, destination):
    """Copy only explicitly reviewed clean-road images and create empty labels."""
    candidates, destination = Path(candidates), Path(destination)
    rows = read_csv(review_csv)
    approved = [row for row in rows if row["decision"] == "verified_clear"]
    if not 15 <= len(approved) <= 30:
        raise ValueError("Require 15–30 explicitly verified clear road images")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary)/"negative-eval"
        (staged/"images").mkdir(parents=True)
        (staged/"labels").mkdir()
        manifest = []
        for row in approved:
            filename = Path(row["filename"])
            if filename.name != row["filename"] or filename.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError("Invalid candidate filename")
            path = candidates/filename
            if sha256(path) != row["sha256"]:
                raise ValueError(f"Candidate changed after review: {filename}")
            if not row["review_notes"].strip() or not all(row[key].strip() for key in
                    ("source_url","source_label_url","original_source","author","license")):
                raise ValueError(f"Missing visual review or provenance: {filename}")
            image = load_rgb(path)
            identifier = hashlib.sha256(row["source_url"].encode()).hexdigest()[:20]
            image_rel = f"images/{identifier}{filename.suffix.lower()}"
            label_rel = f"labels/{identifier}.txt"
            shutil.copyfile(path, staged/image_rel)
            (staged/label_rel).write_text("")
            manifest.append(dict(row,image_id=identifier,prepared_path=image_rel,prepared_label_path=label_rel,
                                 dhash=f"{difference_hash(image):016x}"))
        write_csv(staged/"manifest.csv",manifest)
        verify_negative_set(staged)
        staged.rename(destination)
    return manifest


def verify_negative_set(root, release=None):
    root = Path(root)
    rows = read_csv(root/"manifest.csv")
    if not 15 <= len(rows) <= 30:
        raise ValueError("Expected 15–30 reviewed negative test images")
    if len({r["image_id"] for r in rows}) != len(rows) or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate negative images")
    if release is not None:
        training_rows = [r for r in read_csv(Path(release)/"manifest.csv") if r["split"]]
        for negative in rows:
            variants = augmentation_hashes(root,{"relative_path":negative["prepared_path"]})
            if any(negative["sha256"] == source["sha256"] or (
                    source["dhash"] and any((int(variant,16)^int(source["dhash"],16)).bit_count() <= 5
                                            for variant in variants))
                   for source in training_rows):
                raise ValueError("Possible overlap between negative collection and the primary dataset")
    for row in rows:
        if row["decision"] != "verified_clear" or not row["review_notes"].strip():
            raise ValueError("Every negative must have an explicit visual review")
        if row["license"] != "CC BY 4.0" or not all(row[key].strip() for key in
                ("source_url","source_label_url","original_source","author")):
            raise ValueError("Negative set is missing verified attribution")
        for key in ("prepared_path","prepared_label_path"):
            if not (root/row[key]).resolve().is_relative_to(root.resolve()):
                raise ValueError("Negative manifest path escapes its collection")
        if sha256(root/row["prepared_path"]) != row["sha256"]:
            raise ValueError("A negative image changed")
        if (root/row["prepared_label_path"]).read_bytes() != b"":
            raise ValueError("A negative YOLO label must be empty")
    return rows
