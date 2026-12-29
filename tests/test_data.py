import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.data import (CLASSES, apply_review, group_and_split, materialize,
                      parse_polygons, polygon_to_box, scan_export, verify_release,
                      filename_family, related_pairs, write_csv, read_csv)


class DataTests(unittest.TestCase):
    def test_polygon_box_and_invalid_labels(self):
        polygon = parse_polygons("0 0.1 0.2 0.7 0.2 0.7 0.8 0.1 0.8", (64, 64))[0]
        for actual, expected in zip(polygon_to_box(polygon), (0.4, 0.5, 0.6, 0.6)):
            self.assertAlmostEqual(actual, expected)
        for bad in ("0 .2 .3 .4 .5", "1 0 0 1 0 1 1", "0 0 0 2 0 1 1", "0 0 0 .5 .5 1 1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_polygons(bad, (64, 64))

    def test_missing_is_not_negative(self):
        row = dict(image_id="a", annotation_status="missing_label")
        with self.assertRaises(ValueError):
            apply_review([row], [dict(image_id="a", decision="")])
        result = apply_review([row], [dict(image_id="a", decision="negative")])
        self.assertEqual(result[0]["class_label"], CLASSES[0])

    def test_related_groups_stay_together(self):
        rows = [dict(image_id=str(i), source_group="scene" if i < 2 else "",
                     original_split=("train", "test", "val")[i%3], sha256=str(i),
                     dhash="", label_sha256=str(i), decision="positive", class_label=CLASSES[1])
                for i in range(12)]
        result, pairs, rebuilt = group_and_split(rows, 212)
        self.assertTrue(rebuilt)
        self.assertEqual(result[0]["split"], result[1]["split"])
        self.assertTrue(pairs[0]["cross_original_split"])
        self.assertEqual(result, group_and_split(rows, 212)[0])

    def test_roboflow_lineage_and_transformed_hash(self):
        rows = [dict(image_id=str(i),relative_path=f'{split}/images/{name}.jpg',source_group="",
                     original_split=split,sha256=str(i),dhash=hash_)
                for i,(split,name,hash_) in enumerate([
                    ("train","images175_jpg.rf.abcdef","0000000000000000"),
                    ("test","images175_jpg.rf.123456","ffffffffffffffff"),
                    ("val","other","aaaaaaaaaaaaaaaa")])]
        self.assertEqual(filename_family(rows[0]["relative_path"]),filename_family(rows[1]["relative_path"]))
        pairs = related_pairs(rows,5,{"2":["0000000000000000"]})
        self.assertTrue(any(p["reason"]=="filename_family" and p["cross_original_split"] for p in pairs))
        self.assertTrue(any(p["reason"]=="perceptual" for p in pairs))

    def test_materialize_segmentation_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            for split in ("train", "valid", "test"):
                for folder in ("images", "labels"):
                    (root/split/folder).mkdir(parents=True)
                Image.new("RGB", (20, 16), (50, 70, 90)).save(root/split/"images"/f"{split}.png")
                (root/split/"labels"/f"{split}.txt").write_text("0 0 0 .5 0 .5 .5")
            for i, row in enumerate(scan_export(root)):
                Image.new("RGB", (20, 16), (i*20, 70, 90)).save(root/row["relative_path"])
            rows = scan_export(root)
            # The real saved audit is CSV and therefore stores dimensions as strings.
            write_csv(Path(directory)/"audit.csv",rows)
            rows = read_csv(Path(directory)/"audit.csv")
            rows = apply_review(rows, [dict(image_id=r["image_id"], decision="positive") for r in rows])
            # For a materialization-only fixture keep the intentionally distinct splits.
            for row in rows:
                row.update(split=row["original_split"], group_id=row["image_id"])
            output = Path(directory)/"prepared"
            result = materialize(root, rows, output, {"seed":212})
            self.assertEqual(result["object_classes"],["pothole"])
            self.assertFalse((output/"detection").exists())
            self.assertEqual(verify_release(output),result)
            for split in ("train", "val", "test"):
                self.assertEqual(len(list((output/"segmentation"/"images"/split).iterdir())),1)
            Image.new("RGB",(20,16),"black").save(output/"segmentation"/"images"/"train"/"untracked.png")
            with self.assertRaisesRegex(ValueError,"manifest"):
                verify_release(output)


if __name__ == "__main__":
    unittest.main()
