import tempfile
import unittest
from pathlib import Path

from PIL import Image
from src.data import sha256, write_csv
from src.negatives import prepare_negative_set, verify_negative_set
from src.evaluate import target_masks


class NegativeTests(unittest.TestCase):
    def test_negative_collection_has_empty_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            candidates=root/"candidates"
            candidates.mkdir()
            rows=[]
            for i in range(15):
                path=candidates/f"{i}.png"
                Image.new("RGB",(20,20),(i,30,40)).save(path)
                rows.append(dict(filename=path.name,source_url=f"https://example.invalid/{i}",
                                 source_label_url=f"https://example.invalid/{i}.txt",
                                 original_source="https://example.invalid",author="Fixture",
                                 license="CC BY 4.0",sha256=sha256(path),
                                 decision="verified_clear",review_notes="Synthetic test fixture"))
            review=root/"review.csv"
            write_csv(review,rows)
            output=root/"negative-eval"
            manifest=prepare_negative_set(candidates,review,output)
            self.assertEqual(len(verify_negative_set(output)),15)
            label=output/manifest[0]["prepared_label_path"]
            self.assertEqual(target_masks(label,(20,20)),[])
            label.write_text("0 .1 .1 .5 .1 .5 .5")
            with self.assertRaisesRegex(ValueError,"empty"):
                verify_negative_set(output)
