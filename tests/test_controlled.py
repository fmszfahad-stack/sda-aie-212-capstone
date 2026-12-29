import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.controlled import build_release, test_signature as signature
from src.data import (CLASSES, apply_review, augmentation_hashes, materialize, read_csv,
                      scan_export, sha256, verify_release, write_csv)
from src.negatives import prepare_negative_set


def fixture_image(path, seed):
    path.parent.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    Image.fromarray(rng.integers(0,255,(32,48,3),dtype=np.uint8)).save(path)


class ControlledTests(unittest.TestCase):
    def test_frozen_test_and_empty_development_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/"source"
            for i,split in enumerate(("train","val","test")):
                name=f"{split}-unique"
                fixture_image(source/split/"images"/f"{name}.png",i)
                label=source/split/"labels"/f"{name}.txt"
                label.parent.mkdir(parents=True)
                label.write_text("0 .1 .1 .7 .1 .7 .7")
            audited=scan_export(source)
            audited_rows=apply_review(audited,[dict(image_id=r["image_id"],decision="positive") for r in audited])
            for row in audited_rows:
                row.update(split=row["original_split"],group_id=row["image_id"],review_status="manually_reviewed")
            fingerprint_file=root/"fingerprints.json"
            fingerprint_file.write_text(json.dumps({"audit_sha256":"fixture-audit","fingerprints":{
                r["image_id"]:augmentation_hashes(source,r) for r in audited}}))
            baseline=root/"r1"
            materialize(source,audited_rows,baseline,{"source_audit_sha256":"fixture-audit"})
            original=verify_release(baseline)["manifest_sha256"]
            original_test=signature(read_csv(baseline/"manifest.csv"))
            negative_source=root/"negative-source"
            negative_source.mkdir()
            notes=[]
            for i in range(15):
                photo=negative_source/f"test{i}.png"
                fixture_image(photo,100+i)
                notes.append(dict(filename=photo.name,source_url=f"https://example.invalid/images/test/{photo.name}",
                    source_label_url=f"https://example.invalid/labels/test/{i}.txt",original_source="fixture",
                    author="fixture",license="CC BY 4.0",sha256=sha256(photo),decision="verified_clear",review_notes="fixture"))
            write_csv(root/"negative-review.csv",notes)
            negative_test=root/"negative-test"
            prepare_negative_set(negative_source,root/"negative-review.csv",negative_test)
            development=root/"development"
            rows=[]
            for i in range(55):
                split="train" if i<40 else "val"
                identifier=f"dev-{i}"
                im=f"images/{identifier}.jpg"; lab=f"labels/{identifier}.txt"
                fixture_image(development/im,200+i)
                path=development/lab
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(b"")
                digest=sha256(development/im)
                rows.append(dict(image_id=identifier,filename=f"{i}.jpg",split=split,prepared_path=im,
                    prepared_label_path=lab,sha256=digest,source_sha256=digest,source_label_bytes="0",
                    decision="verified_clear",review_notes="fixture",license="CC BY 4.0",author="fixture",
                    original_source="fixture",source_url=f"https://example.invalid/images/{split}/{i}.jpg",
                    source_label_url=f"https://example.invalid/labels/{split}/{i}.txt"))
            write_csv(development/"manifest.csv",rows)
            release=root/"r2"
            result=build_release(baseline,development,negative_test,fingerprint_file,release)
            self.assertEqual(result["counts"]["train"][CLASSES[0]],40)
            self.assertEqual(result["counts"]["val"][CLASSES[0]],15)
            self.assertEqual(result["counts"]["test"],{CLASSES[1]:1})
            self.assertEqual(signature(read_csv(release/"manifest.csv")),original_test)
            self.assertEqual(verify_release(baseline)["manifest_sha256"],original)
            self.assertEqual(build_release(baseline,development,negative_test,fingerprint_file,release),result)
