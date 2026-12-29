import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.coco import convert_coco_export
from src.data import scan_export, parse_polygons, polygon_to_box, apply_review, materialize


class CocoTests(unittest.TestCase):
    def test_convert_and_materialize(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root/"raw"
            for split in ("train", "valid", "test"):
                folder = raw/split
                folder.mkdir(parents=True)
                images = []
                for image_id, filename in enumerate(("positive.png", "negative.png", "unsupported.png"), 1):
                    Image.new("RGB", (100, 50), (image_id*30, 100, 0)).save(folder/filename)
                    images.append(dict(id=image_id, file_name=filename, width=100, height=50))
                annotations = [
                    dict(id=1, image_id=1, category_id=7, segmentation=[[10,5,50,5,50,25,10,25]]),
                    dict(id=2, image_id=1, category_id=7, segmentation=[[60,30,80,30,80,40,60,40]]),
                    dict(id=3, image_id=3, category_id=7, segmentation={"counts": [], "size": [50,100]}),
                ]
                (folder/"_annotations.coco.json").write_text(json.dumps(dict(images=images,
                    categories=[dict(id=0,name="unused parent"),dict(id=7,name="pothole")],
                    annotations=annotations)))
            converted = convert_coco_export(raw, root/"converted")
            rows = scan_export(converted)
            self.assertEqual(len(rows), 9)
            self.assertEqual(sum(r["annotation_status"]=="valid_polygon" for r in rows), 3)
            self.assertEqual(sum(r["annotation_status"]=="empty_label" for r in rows), 3)
            self.assertEqual(sum(r["annotation_status"]=="malformed" for r in rows), 3)
            for row in rows:
                if row["annotation_status"]=="malformed":
                    self.assertIn("RLE", row["notes"])
            review = [dict(image_id=r["image_id"], decision={
                "valid_polygon":"positive", "empty_label":"negative", "malformed":"exclude"
            }[r["annotation_status"]], notes="fixture review") for r in rows]
            accepted = apply_review(rows, review)
            for row in accepted:
                row["split"] = row["original_split"] if row["decision"]!="exclude" else ""
            release = root/"release"
            materialize(converted, accepted, release, {"seed":212})
            positive = next(r for r in accepted if r["split"]=="train" and r["decision"]=="positive")
            segments = release/"segmentation"/"labels"/"train"/(positive["image_id"]+".txt")
            polygons = parse_polygons(segments.read_text(), (100,50))
            self.assertEqual(len(polygons),2)
            for actual, expected in zip(polygon_to_box(polygons[0]), (.3,.3,.4,.4)):
                self.assertAlmostEqual(actual,expected)
            negative = next(r for r in accepted if r["split"]=="train" and r["decision"]=="negative")
            self.assertEqual((release/negative["prepared_label_path"]).read_bytes(), b"")
            self.assertFalse((release/"detection").exists())
            self.assertFalse((raw/"train"/"labels").exists())
