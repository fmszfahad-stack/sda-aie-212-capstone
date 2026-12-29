"""Audit a YOLO polygon export and materialize a common dataset release."""
import csv
import hashlib
import json
import math
import random
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

SOURCE = "potdet/pothole-detection-o4ys9"
VERSION = "2"
SPLITS = ("train", "val", "test")
CLASSES = ("no_pothole_visible", "pothole_present")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def safe_extract(archive, destination):
    """Reject ZIP entries outside the chosen data directory."""
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            target = (destination / entry.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive entry: {entry.filename}")
        zipped.extractall(destination)


def find_dataset_root(root):
    matches = sorted(Path(root).rglob("data.yaml"))
    if len(matches) != 1:
        raise ValueError(f"Expected one data.yaml, found {len(matches)}. Check export.")
    return matches[0].parent


def load_rgb(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def difference_hash(image):
    """64-bit perceptual fingerprint, a near-duplicate candidate heuristic."""
    small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata())
    result = 0
    for y in range(8):
        for x in range(8):
            result = (result << 1) | (pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return result


def polygon_to_box(points):
    xs, ys = zip(*points)
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    if x1 == x2 or y1 == y2:
        raise ValueError("Degenerate bounding box")
    return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)


def parse_polygons(text, size):
    """Check every row and reject box-only exports, invalid IDs and empty shapes."""
    polygons = []
    width, height = size
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if fields[0] != "0" or len(fields) < 7 or len(fields) % 2 == 0:
            raise ValueError(f"Line {line_number}: expected class 0 and >=3 polygon points")
        coordinates = [float(x) for x in fields[1:]]
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in coordinates):
            raise ValueError(f"Line {line_number}: coordinate outside [0,1]")
        points = list(zip(coordinates[::2], coordinates[1::2]))
        if len(set(points)) < 3:
            raise ValueError("Fewer than three distinct points")
        polygon_to_box(points)
        area2 = abs(sum(x * points[(i+1) % len(points)][1] -
                        y * points[(i+1) % len(points)][0] for i, (x, y) in enumerate(points)))
        if area2 <= 0:
            raise ValueError("Zero-area polygon")
        mask = Image.new("1", size)
        ImageDraw.Draw(mask).polygon([(x * (width-1), y * (height-1)) for x, y in points], fill=1)
        if not mask.getbbox():
            raise ValueError("Empty rasterized mask")
        polygons.append(points)
    return polygons


def scan_export(root):
    """Scan source images in the published folders. Missing labels need review."""
    root = Path(root)
    issues_path = root / "conversion-issues.json"
    conversion_issues = json.loads(issues_path.read_text(encoding="utf-8")) if issues_path.exists() else {}
    rows = []
    for split in SPLITS:
        folders = [root / name for name in (("valid", "val") if split == "val" else (split,))]
        present = [folder for folder in folders if (folder / "images").is_dir()]
        if len(present) != 1:
            raise ValueError(f"Expected one images directory for {split}")
        folder = present[0]
        images = sorted(p for p in (folder / "images").rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError(f"No images found in {folder}")
        expected = set()
        for path in images:
            relative = path.relative_to(root).as_posix()
            label = folder / "labels" / path.relative_to(folder / "images").with_suffix(".txt")
            if label in expected:
                raise ValueError(f"Multiple source images share a label file: {label}")
            expected.add(label)
            row = dict(image_id=hashlib.sha256(relative.encode()).hexdigest()[:20],
                       relative_path=relative, label_path=label.relative_to(root).as_posix(),
                       source=SOURCE, version=VERSION, source_group="", original_split=split,
                       width=0, height=0, sha256=sha256(path), label_sha256="",
                       dhash="", annotation_status="malformed", class_label="", notes="")
            try:
                with Image.open(path) as original:
                    orientation = original.getexif().get(274, 1)
                image = load_rgb(path)
                row.update(width=image.width, height=image.height, dhash=f"{difference_hash(image):016x}")
                if orientation != 1:
                    raise ValueError("Unexpected EXIF rotation; verify polygon orientation")
                if label.exists():
                    row["label_sha256"] = sha256(label)
                    polygons = parse_polygons(label.read_text(encoding="utf-8"), image.size)
                    row["annotation_status"] = "valid_polygon" if polygons else "empty_label"
                else:
                    row["annotation_status"] = "missing_label"
            except (OSError, ValueError, SyntaxError) as error:
                row["notes"] = conversion_issues.get(relative, str(error))
            rows.append(row)
        orphaned = set((folder / "labels").rglob("*.txt")) - expected
        if orphaned:
            raise ValueError(f"Found {len(orphaned)} orphan label files in {folder}")
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    with Path(path).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def make_review_template(rows, path):
    review = [dict(image_id=row["image_id"], relative_path=row["relative_path"],
                   annotation_status=row["annotation_status"], decision="",
                   source_group="", notes=row["notes"]) for row in rows]
    write_csv(path, review)


def contact_sheets(root, rows, destination, per_sheet=24):
    """Show polygons on source photos with IDs for manual audit, including negatives."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(rows), per_sheet):
        sheet = Image.new("RGB", (1000, 220 * math.ceil(min(per_sheet, len(rows)-start)/4)), "#f1f4f7")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(rows[start:start+per_sheet]):
            x, y = i % 4 * 250, i // 4 * 220
            try:
                photo = load_rgb(Path(root) / row["relative_path"])
                if row["annotation_status"] == "valid_polygon":
                    polygons = parse_polygons((Path(root)/row["label_path"]).read_text(), photo.size)
                    overlay = ImageDraw.Draw(photo)
                    for polygon in polygons:
                        xy = [(p[0]*(photo.width-1), p[1]*(photo.height-1)) for p in polygon]
                        overlay.line(xy + [xy[0]], fill="#ffbf38", width=max(2, photo.width//160))
                photo.thumbnail((240, 180))
                sheet.paste(photo, (x + (250-photo.width)//2, y))
            except (OSError, ValueError):
                draw.text((x+5, y+80), "Decode/label error", fill="black")
            draw.text((x+5, y+182), row["image_id"], fill="black")
            draw.text((x+5, y+198), row["annotation_status"], fill="black")
        sheet.save(destination / f"audit-{start//per_sheet+1:02}.jpg")


def apply_review(rows, review):
    decisions = {r["image_id"]: r for r in review}
    if len(decisions) != len(review) or set(decisions) != {r["image_id"] for r in rows}:
        raise ValueError("Review CSV must contain every image ID exactly once")
    accepted = []
    for row in rows:
        decision = decisions[row["image_id"]]
        result = dict(row, decision=decision["decision"].strip().lower(),
                      source_group=decision.get("source_group", "").strip(),
                      notes=decision.get("notes", ""))
        state = result["decision"]
        if state == "exclude":
            if not result["notes"].strip():
                raise ValueError(f"Exclusions require a reason: {row['image_id']}")
        elif state == "positive" and row["annotation_status"] == "valid_polygon":
            result["class_label"] = CLASSES[1]
        elif state == "negative" and row["annotation_status"] in {"empty_label", "missing_label"}:
            result["class_label"] = CLASSES[0]
        else:
            raise ValueError(f"Unreviewed or invalid decision for {row['image_id']}: {state}")
        accepted.append(result)
    return accepted


def filename_family(relative_path):
    """Roboflow appends .rf.<export hash> to derivatives of the same source."""
    stem = Path(relative_path).stem.lower().split(".rf.", 1)[0]
    return re.sub(r"(?:[_-](?:aug|flip|rotate|rot|crop)(?:[_-]?\d+)?)+$", "", stem)


def augmentation_hashes(root, row):
    """Catch flipped and rotated near-copies in addition to the saved dHash."""
    image = load_rgb(Path(root)/row["relative_path"])
    transforms = (None, Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.ROTATE_90,
                  Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270,
                  Image.Transpose.FLIP_TOP_BOTTOM, Image.Transpose.TRANSPOSE,
                  Image.Transpose.TRANSVERSE)
    return sorted({f"{difference_hash(image if transform is None else image.transpose(transform)):016x}"
                   for transform in transforms})


def related_pairs(rows, distance=5, fingerprints=None):
    """Conservatively connect filename families, exact/near hashes, and scenes."""
    fingerprints = fingerprints or {}
    pairs = []
    family = [filename_family(r["relative_path"]) if r.get("relative_path") else "" for r in rows]
    hashes = [tuple(int(h, 16) for h in fingerprints.get(r["image_id"], [r["dhash"]]) if h)
              for r in rows]
    original = [int(r["dhash"], 16) if r.get("dhash") else None for r in rows]
    for i, left in enumerate(rows):
        for j in range(i):
            right = rows[j]
            if left["sha256"] == right["sha256"]:
                reason = "exact"
            elif family[i] and family[i] == family[j]:
                reason = "filename_family"
            elif left["source_group"] and left["source_group"] == right["source_group"]:
                reason = "scene"
            elif ((original[i] is not None and any((original[i]^h).bit_count() <= distance for h in hashes[j]))
                  or (original[j] is not None and any((original[j]^h).bit_count() <= distance for h in hashes[i]))):
                reason = "perceptual"
            else:
                continue
            pairs.append(dict(left=left["image_id"], right=right["image_id"], reason=reason,
                              cross_original_split=left["original_split"] != right["original_split"]))
    return pairs


def group_and_split(rows, seed=212, distance=5, fingerprints=None):
    """Keep exact/near duplicates and known scene clusters together.

    Excluded rows still link related accepted images transitively. Rebuild splits
    only when a cluster crosses the publisher split. Exact duplicate images
    with differing annotations must be resolved during review.
    """
    rows = [dict(row) for row in rows]
    parent = list(range(len(rows)))
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        parent[find(b)] = find(a)
    pairs = related_pairs(rows, distance, fingerprints)
    indices = {row["image_id"]: i for i, row in enumerate(rows)}
    for pair in pairs:
        union(indices[pair["left"]], indices[pair["right"]])
    unique = {}
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        row["split"] = ""
        row["group_id"] = rows[find(i)]["image_id"]
        if row["decision"] == "exclude":
            continue
        previous = unique.get(row["sha256"])
        if previous is not None:
            if previous["class_label"] != row["class_label"] or (
                row["class_label"] == CLASSES[1] and previous["label_sha256"] != row["label_sha256"]
            ):
                    raise ValueError(f"Conflicting exact duplicate labels: {previous['image_id']} and {row['image_id']}. "
                                     "Compare outlines and explicitly exclude the incorrect or redundant copy.")
            row["decision"] = "excluded_exact_duplicate"
            row["notes"] = f"Duplicate of {previous['image_id']}"
            continue
        unique[row["sha256"]] = row
        groups[row["group_id"]].append(row)
    rebuild = any(len({r["original_split"] for r in group}) > 1 for group in groups.values())
    if rebuild:
        rng = random.Random(seed)
        ordered = list(groups.values())
        rng.shuffle(ordered)
        ordered.sort(key=len, reverse=True)
        counts = Counter()
        targets = dict(zip(SPLITS, (0.7, 0.2, 0.1)))
        labels = Counter(r["class_label"] for r in unique.values())
        positive_groups = [group for group in ordered if any(r["class_label"] == CLASSES[1] for r in group)]
        if len(positive_groups) < 3:
            raise ValueError("Fewer than three independent positive groups; inspect related-image links.")
        reserved = {group[0]["group_id"]: split for group, split in zip(positive_groups[:3], SPLITS)}
        for group in ordered:
            composition = Counter(r["class_label"] for r in group)
            def cost(split):
                return sum((counts[split, cls]+n)**2/(max(1, labels[cls])*targets[split]) -
                           counts[split, cls]**2/(max(1, labels[cls])*targets[split])
                           for cls, n in composition.items())
            split = reserved.get(group[0]["group_id"]) or min(SPLITS, key=cost)
            for row in group:
                row["split"] = split
                counts[split, row["class_label"]] += 1
    else:
        for row in unique.values():
            row["split"] = row["original_split"]
    assert all(len({r["split"] for r in group}) == 1 for group in groups.values())
    assigned = {r["image_id"]: r["split"] for r in rows}
    if any(assigned[p["left"]] and assigned[p["right"]] and assigned[p["left"]] != assigned[p["right"]]
           for p in pairs):
        raise ValueError("A related image pair crosses the prepared split")
    return rows, pairs, rebuild


def materialize(root, rows, output, metadata):
    """Create the segmentation dataset from one immutable manifest."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"{output} exists. Use a new release directory to preserve prior splits.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # A failed copy must not leave a directory that appears to be a frozen release.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".preparing-") as temporary:
        staged = Path(temporary)/"release"
        result = _write_release(Path(root), rows, staged, metadata, output)
        staged.rename(output)
    return result


def _write_release(root, rows, output, metadata, final_path):
    active = [row for row in rows if row["split"]]
    if any(not any(r["split"] == split and r["class_label"] == CLASSES[1] for r in active)
           for split in SPLITS):
        raise ValueError("Each split must have at least one positive image.")
    output.mkdir(parents=True)
    for row in rows:
        row.update(prepared_path="", prepared_label_path="", prepared_label_sha256="")
    task = output/"segmentation"
    for split in SPLITS:
        for folder in ("images", "labels"):
            (task/folder/split).mkdir(parents=True)
    for row in active:
        source = root / row["relative_path"]
        if sha256(source) != row["sha256"]:
            raise ValueError(f"Source changed: {source}")
        filename = row["image_id"] + source.suffix.lower()
        row["prepared_path"] = f"segmentation/images/{row['split']}/{filename}"
        row["prepared_label_path"] = f"segmentation/labels/{row['split']}/{row['image_id']}.txt"
        shutil.copyfile(source, output/row["prepared_path"])
        labels = []
        label = root / row["label_path"]
        if row["label_sha256"]:
            if not label.exists() or sha256(label) != row["label_sha256"]:
                raise ValueError(f"Label changed: {label}")
        elif label.exists():
            raise ValueError(f"New label appeared after audit: {label}")
        if row["class_label"] == CLASSES[1]:
            polygons = parse_polygons(label.read_text(), (int(row["width"]), int(row["height"])))
            if not polygons:
                raise ValueError(f"Positive image has no polygons: {source}")
            labels = ["0 " + " ".join(str(v) for p in polygon for v in p) for polygon in polygons]
        elif label.exists() and label.read_text().strip():
            raise ValueError(f"Negative image has nonempty annotations: {source}")
        prepared_label = output/row["prepared_label_path"]
        prepared_label.write_text("\n".join(labels))
        row["prepared_label_sha256"] = sha256(prepared_label)
    (task/"data.yaml").write_text(json.dumps(dict(path=str((final_path/"segmentation").resolve()),
        train="images/train", val="images/val", test="images/test", names={0: "pothole"}), indent=2))
    write_csv(output/"manifest.csv", rows)
    counts = {split: dict(Counter(r["class_label"] for r in active if r["split"] == split)) for split in SPLITS}
    result = dict(metadata, counts=counts, excluded=len(rows)-len(active),
                  manifest_sha256=sha256(output/"manifest.csv"), object_classes=["pothole"])
    (output/"RELEASE.json").write_text(json.dumps(result, indent=2))
    return result


def verify_release(release):
    release = Path(release).resolve()
    info = json.loads((release/"RELEASE.json").read_text())
    if info["manifest_sha256"] != sha256(release/"manifest.csv"):
        raise ValueError("The frozen manifest changed")
    rows = read_csv(release/"manifest.csv")
    groups = defaultdict(set)
    filenames = defaultdict(set)
    hashes = defaultdict(set)
    expected_images, expected_labels = set(), set()
    for row in rows:
        if row["split"]:
            if row["split"] not in SPLITS or not row["group_id"]:
                raise ValueError("Invalid split or missing related-image group")
            groups[row["group_id"]].add(row["split"])
            filenames[filename_family(row["relative_path"])].add(row["split"])
            hashes[row["sha256"]].add(row["split"])
            image = (release/row["prepared_path"]).resolve()
            label = (release/row["prepared_label_path"]).resolve()
            if image.parent != release/"segmentation"/"images"/row["split"] or label.parent != release/"segmentation"/"labels"/row["split"]:
                raise ValueError("A prepared file is outside its manifest split")
            expected_images.add(image)
            expected_labels.add(label)
            if sha256(image) != row["sha256"]:
                raise ValueError("A prepared image changed after freezing")
            if sha256(label) != row["prepared_label_sha256"]:
                raise ValueError("A prepared annotation changed after freezing")
    if any(len(splits) > 1 for mapping in (groups, filenames, hashes) for splits in mapping.values()):
        raise ValueError("Frozen release has a group or duplicate crossing splits")
    actual_images = {p.resolve() for p in (release/"segmentation"/"images").rglob("*")
                     if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
    actual_labels = {p.resolve() for p in (release/"segmentation"/"labels").rglob("*.txt")}
    if actual_images != expected_images or actual_labels != expected_labels:
        raise ValueError("Prepared files differ from the frozen manifest")
    dataset = json.loads((release/"segmentation"/"data.yaml").read_text())
    if dataset != dict(path=str(release/"segmentation"),train="images/train",val="images/val",
                       test="images/test",names={"0":"pothole"}):
        raise ValueError("Dataset paths or class mapping differ from the frozen release")
    return info
