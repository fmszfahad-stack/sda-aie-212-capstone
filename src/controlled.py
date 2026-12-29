"""Extend the frozen release with reviewed background-only training and validation images."""
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from src.data import (augmentation_hashes, difference_hash, load_rgb, read_csv, sha256,
                      verify_release, write_csv)
from src.negatives import verify_negative_set

EXPECTED = {"train":40,"val":15}


def near(a,b,distance=5):
    return any((x^y).bit_count() <= distance for x in a for y in b)


def test_signature(rows):
    values = [(r["image_id"],r["sha256"],r["prepared_label_sha256"],r["group_id"])
              for r in rows if r["split"]=="test"]
    return hashlib.sha256(json.dumps(sorted(values),separators=(",",":")).encode()).hexdigest()


def verify_development(root, baseline, negative_test, fingerprint_file):
    root,baseline,negative_test=map(Path,(root,baseline,negative_test))
    base=verify_release(baseline)
    primary=read_csv(baseline/"manifest.csv")
    heldout=verify_negative_set(negative_test)
    fingerprints=json.loads(Path(fingerprint_file).read_text())
    if fingerprints["audit_sha256"] != base["source_audit_sha256"] or set(fingerprints["fingerprints"]) != {r["image_id"] for r in primary}:
        raise ValueError("Fingerprint cache differs from the frozen primary audit")
    protected=[(r["sha256"],tuple(int(h,16) for h in fingerprints["fingerprints"][r["image_id"]]))
               for r in primary]
    for row in heldout:
        protected.append((row["sha256"],tuple(int(h,16) for h in augmentation_hashes(
            negative_test,{"relative_path":row["prepared_path"]}))))
    entries=read_csv(root/"manifest.csv")
    if dict(Counter(r["split"] for r in entries)) != EXPECTED:
        raise ValueError("Expected 40 training and 15 validation negatives")
    seen=set()
    for row in entries:
        if row["decision"]!="verified_clear" or not row["review_notes"].strip() or row["license"]!="CC BY 4.0":
            raise ValueError("Development image lacks review or license")
        if not all(row[key].strip() for key in ("source_url","source_label_url","source_sha256","original_source","author")):
            raise ValueError("Development image lacks provenance")
        if f"/images/{row['split']}/" not in row["source_url"] or f"/labels/{row['split']}/" not in row["source_label_url"]:
            raise ValueError("Image must retain the original HRP4K train/val video split")
        if row["source_label_bytes"]!="0":
            raise ValueError("Source label was not verified empty")
        if row["image_id"] in seen:
            raise ValueError("Duplicate development ID")
        seen.add(row["image_id"])
        image=(root/row["prepared_path"]).resolve()
        label=(root/row["prepared_label_path"]).resolve()
        if not all(p.is_relative_to(root.resolve()) for p in (image,label)):
            raise ValueError("Development paths escape the collection")
        if sha256(image)!=row["sha256"] or label.read_bytes()!=b"":
            raise ValueError("Development image or empty label changed")
        hashes=tuple(int(h,16) for h in augmentation_hashes(root,{"relative_path":row["prepared_path"]}))
        if any(row["sha256"]==sha or row["source_sha256"]==sha or near(hashes,variants)
               for sha,variants in protected):
            raise ValueError(f"Possible duplicate with a primary, test or development image: {row['filename']}")
        protected.append((row["sha256"],hashes))
    return entries


def build_release(baseline, development, negative_test, fingerprint_file, destination):
    baseline,development,destination=map(Path,(baseline,development,destination))
    old=verify_release(baseline)
    old_rows=read_csv(baseline/"manifest.csv")
    original_test=test_signature(old_rows)
    if destination.exists():
        info=verify_release(destination)
        if (info["parent_manifest_sha256"]!=old["manifest_sha256"] or
            info["development_manifest_sha256"]!=sha256(development/"manifest.csv") or
            test_signature(read_csv(destination/"manifest.csv"))!=original_test):
            raise ValueError("Existing controlled release does not match its inputs")
        return info
    entries=verify_development(development,baseline,negative_test,fingerprint_file)
    if any(row["image_id"] in {r["image_id"] for r in old_rows} for row in entries):
        raise ValueError("Image ID conflicts with baseline")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged=Path(temporary)/"release"
        staged.mkdir()
        for row in old_rows:
            if row["split"]:
                for key in ("prepared_path","prepared_label_path"):
                    target=staged/row[key]
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(baseline/row[key],target)
        rows=list(old_rows)
        for entry in entries:
            split=entry["split"]
            image=development/entry["prepared_path"]
            identifier=entry["image_id"]
            image_rel=f"segmentation/images/{split}/{identifier}.jpg"
            label_rel=f"segmentation/labels/{split}/{identifier}.txt"
            shutil.copyfile(image,staged/image_rel)
            (staged/label_rel).write_bytes(b"")
            width,height=load_rgb(image).size
            row=dict.fromkeys(old_rows[0],"")
            row.update(image_id=identifier,relative_path=f"hrp4k-dev/{split}/{identifier}.jpg",
                label_path=f"hrp4k-dev/{split}/{identifier}.txt",source="HRP4K",version="1.01",
                source_group=f"hrp4k-{split}",original_split=split,width=width,height=height,
                sha256=entry["sha256"],label_sha256=sha256(staged/label_rel),
                dhash=f"{difference_hash(load_rgb(image)):016x}",annotation_status="empty_label",
                class_label="no_pothole_visible",notes=entry["review_notes"],decision="negative",
                review_status="manually_reviewed",split=split,group_id=f"hrp4k-{split}",
                prepared_path=image_rel,prepared_label_path=label_rel,
                prepared_label_sha256=sha256(staged/label_rel))
            rows.append(row)
        if test_signature(rows)!=original_test:
            raise ValueError("Independent test changed")
        write_csv(staged/"manifest.csv",rows)
        shutil.copyfile(development/"manifest.csv",staged/"development-manifest.csv")
        (staged/"segmentation"/"data.yaml").write_text(json.dumps(dict(
            path=str((destination/"segmentation").resolve()),train="images/train",val="images/val",
            test="images/test",names={0:"pothole"}),indent=2))
        counts={split:dict(Counter(r["class_label"] for r in rows if r["split"]==split))
                for split in ("train","val","test")}
        info=dict(old,parent_manifest_sha256=old["manifest_sha256"],
                  development_manifest_sha256=sha256(development/"manifest.csv"),
                  independent_test_signature=original_test,counts=counts,
                  review_status_counts=dict(Counter(r["review_status"] for r in rows)),
                  manually_reviewed_by_split=dict(Counter(r["split"] for r in rows
                      if r["review_status"]=="manually_reviewed" and r["split"])),
                  manifest_sha256=sha256(staged/"manifest.csv"))
        (staged/"RELEASE.json").write_text(json.dumps(info,indent=2))
        staged.rename(destination)
    return verify_release(destination)


def compare_reports(home):
    """Compare the original and controlled experiments on identical held-out inputs."""
    home=Path(home)
    baseline=home/"data"/"prepared-capstone-r1"
    controlled=home/"data"/"prepared-capstone-r2"
    if test_signature(read_csv(baseline/"manifest.csv"))!=test_signature(read_csv(controlled/"manifest.csv")):
        raise ValueError("Test inputs differ")
    artifacts=home/"artifacts"
    def read(folder,name):
        return json.loads((artifacts/folder/name).read_text())
    old=read("capstone-test","test-report.json")
    new=read("capstone-test-v3","test-report.json")
    neg_old=read("capstone-negative-test","negative-report.json")
    neg_new=read("capstone-negative-test-v3","negative-report.json")
    if (old["manifest_sha256"]!=verify_release(baseline)["manifest_sha256"] or
        new["manifest_sha256"]!=verify_release(controlled)["manifest_sha256"] or
        old["checkpoint_sha256"]!=sha256(artifacts/"capstone-model"/"best.pt") or
        new["checkpoint_sha256"]!=sha256(artifacts/"capstone-model-v3"/"best.pt") or
        old["checkpoint_sha256"]!=neg_old["checkpoint_sha256"] or
        new["checkpoint_sha256"]!=neg_new["checkpoint_sha256"] or
        neg_old["negative_manifest_sha256"]!=neg_new["negative_manifest_sha256"] or
        old["match_iou"]!=new["match_iou"] or
        old["ap_confidence_floor"]!=new["ap_confidence_floor"] or
        old["operating_point"]["nms"]!=new["operating_point"]["nms"]):
        raise ValueError("Evaluation reports do not identify comparable datasets or checkpoints")
    fields=("images","tp","fp","fn","precision","recall","mask_f1","mean_image_mask_iou",
            "coverage_mae_pp","mask_map50","mask_map50_95")
    comparison=[]
    for name in fields:
        comparison.append(dict(dataset="primary_test",metric=name,baseline=old["metrics"][name],controlled=new["metrics"][name]))
    for name in ("images","fp","negative_images_with_false_positives","negative_image_false_positive_rate","coverage_mae_pp"):
        comparison.append(dict(dataset="negative_test",metric=name,baseline=neg_old["metrics"][name],controlled=neg_new["metrics"][name]))
    output=artifacts/"capstone-comparison-v3.csv"
    write_csv(output,comparison)
    return comparison
