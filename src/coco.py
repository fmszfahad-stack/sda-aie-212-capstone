"""Convert Roboflow's split COCO polygon export to an auditable YOLO source."""
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

from src.data import IMAGE_EXTENSIONS, SPLITS, parse_polygons


def convert_coco_export(raw, destination):
    """Preserve raw files, remap pothole to 0, and normalize polygon coordinates.

    Unsupported or malformed instance masks are flagged for exclusion during the
    audit. COCO RLE and disconnected multipart instances cannot be represented
    faithfully as a single YOLO polygon.
    """
    raw, destination = Path(raw), Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    exports = list(raw.rglob("_annotations.coco.json"))
    split_files = {}
    for path in exports:
        split = "val" if path.parent.name == "valid" else path.parent.name
        if split not in SPLITS or split in split_files:
            raise ValueError(f"Unexpected or duplicate COCO split: {path}")
        split_files[split] = path
    if set(split_files) != set(SPLITS):
        raise ValueError("Expected COCO JSON in train, valid (or val), and test folders.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    issues = {}
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary)/"converted"
        for split, annotations_path in split_files.items():
            data = json.loads(annotations_path.read_text(encoding="utf-8-sig"))
            categories = {c["id"]: c["name"].strip().lower() for c in data["categories"]}
            if "pothole" not in categories.values():
                raise ValueError(f"No pothole category in {annotations_path}")
            images = {im["id"]: im for im in data["images"]}
            if len(images) != len(data["images"]):
                raise ValueError(f"Duplicate image IDs in {annotations_path}")
            annotations = defaultdict(list)
            for ann in data["annotations"]:
                if ann["image_id"] not in images:
                    raise ValueError(f"Orphan COCO annotation {ann.get('id')}")
                if categories.get(ann["category_id"]) != "pothole":
                    raise ValueError(f"Unexpected annotated category {ann['category_id']}")
                annotations[ann["image_id"]].append(ann)
            folder = annotations_path.parent
            image_dir, label_dir = staged/split/"images", staged/split/"labels"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            named = set()
            for image_id, record in images.items():
                name = Path(record["file_name"])
                source = (folder/name).resolve()
                if name.is_absolute() or ".." in name.parts or not source.is_relative_to(folder.resolve()) or name.suffix.lower() not in IMAGE_EXTENSIONS:
                    raise ValueError(f"Invalid COCO image filename: {name}")
                target = image_dir/name
                label = label_dir/name.with_suffix(".txt")
                if source in named or label.exists():
                    raise ValueError(f"Duplicate image or label path: {name}")
                named.add(source)
                target.parent.mkdir(parents=True, exist_ok=True)
                label.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                try:
                    with Image.open(source) as image:
                        width, height = image.size
                    if (width, height) != (record["width"], record["height"]):
                        raise ValueError("COCO dimensions differ from image dimensions")
                    lines = []
                    for ann in annotations[image_id]:
                        segmentation = ann.get("segmentation")
                        if ann.get("iscrowd") or not isinstance(segmentation, list) or len(segmentation) != 1:
                            raise ValueError(f"Annotation {ann.get('id')}: unsupported crowd, RLE, missing or multipart polygon")
                        coords = segmentation[0]
                        if not isinstance(coords, list) or len(coords) < 6 or len(coords) % 2:
                            raise ValueError(f"Annotation {ann.get('id')}: invalid polygon")
                        normalized = [float(value)/(width if i % 2 == 0 else height)
                                      for i, value in enumerate(coords)]
                        lines.append("0 " + " ".join(str(value) for value in normalized))
                    text = "\n".join(lines)
                    parse_polygons(text, (width, height))
                    label.write_text(text, encoding="utf-8")
                except (OSError, ValueError, TypeError) as error:
                    relative = target.relative_to(staged).as_posix()
                    issues[relative] = str(error)
                    # Deliberately invalid label: the common audit must reject
                    # this image rather than treating it as a negative.
                    label.write_text("invalid COCO annotation", encoding="utf-8")
            actual = {p.resolve() for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS}
            if actual != named:
                raise ValueError(f"COCO image records do not match files in {folder}")
        (staged/"data.yaml").write_text(json.dumps({"names": ["pothole"]}), encoding="utf-8")
        (staged/"conversion-issues.json").write_text(json.dumps(issues, indent=2), encoding="utf-8")
        staged.rename(destination)
    return destination
