import json
import importlib.util
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.data import scan_export, sha256, make_review_template, write_csv, read_csv
from src.review import load_existing_audit, prepare_review, plan_release, show_review, sampled_review_queue


class ReviewTests(unittest.TestCase):
    def test_resume_preserves_blank_review_and_prioritizes_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            root = home/"data"/"converted-potdet-v2-yolo"
            raw = home/"data"/"potdet-v2-import.zip"
            audit = home/"artifacts"/"audit-v2"
            audit.mkdir(parents=True)
            for index,split in enumerate(("train","val","test")):
                for sub in ("images","labels"):
                    (root/split/sub).mkdir(parents=True)
                filename = "same_jpg.rf."+str(index) if index<2 else "different"
                Image.new("RGB",(30,30),(index*80,20,100)).save(root/split/"images"/(filename+".png"))
                (root/split/"labels"/(filename+".txt")).write_text("0 0 0 0.5 0 0.5 0.5")
            raw.write_bytes(b"synthetic archive fingerprint")
            rows = scan_export(root)
            write_csv(audit/"source-audit.csv",rows)
            make_review_template(rows,audit/"review.csv")
            (audit/"source-summary.json").write_text(json.dumps({
                "archive_sha256":sha256(raw),"published_folder_counts":dict(Counter(r["original_split"] for r in rows))
            }))
            original = (audit/"review.csv").read_bytes()
            source,audit_path,saved,_ = load_existing_audit(home)
            queue,progress,fingerprints = prepare_review(source,audit_path,saved)
            self.assertEqual(len(queue),3)
            self.assertTrue(any("filename_family" in r["flags"] for r in queue))
            self.assertTrue(all(not r["decision"] for r in read_csv(progress)))
            self.assertEqual((audit/"review.csv").read_bytes(),original)
            with self.assertRaises(ValueError):
                plan_release(saved,progress,fingerprints)

    def test_sample_allows_structural_only_and_keeps_heldout_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [dict(image_id=str(i),relative_path=f"road{i}.jpg",source_group="",
                         original_split=("train" if i<24 else "val" if i<36 else "test"),
                         annotation_status="valid_polygon",sha256=str(i),label_sha256=str(i),
                         dhash="",notes="",class_label="") for i in range(48)]
            rows[1]["sha256"]=rows[0]["sha256"]
            progress=Path(directory)/"review.csv"
            make_review_template(rows,progress)
            sample=sampled_review_queue(rows,rows,progress,{})
            self.assertIn("0",{r["image_id"] for r in sample})
            self.assertIn("1",{r["image_id"] for r in sample})
            self.assertEqual(len(sample),26)
            decisions=read_csv(progress)
            for entry in decisions:
                if entry["image_id"] in {r["image_id"] for r in sample}:
                    entry["decision"]="positive"
                    if entry["image_id"]=="1":
                        entry.update(decision="exclude",notes="Conflicting copy")
            write_csv(progress,decisions)
            assigned,_,_=plan_release(rows,progress,{})
            self.assertTrue(any(r["review_status"]=="structural_only" and r["split"] for r in assigned))
            self.assertTrue(any(r["review_status"]=="manually_reviewed" and r["split"]=="test" for r in assigned))

    @unittest.skipUnless(importlib.util.find_spec("ipywidgets"),"Widget package is available in Colab")
    def test_review_widget_requires_explicit_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            queue = []
            for i in range(2):
                image_id = str(i)
                Image.new("RGB",(32,32),(i*100,20,80)).save(root/f"{i}.png")
                (root/f"{i}.txt").write_text("0 .1 .1 .8 .1 .8 .8")
                queue.append(dict(image_id=image_id, relative_path=f"{i}.png",
                                  label_path=f"{i}.txt", annotation_status="valid_polygon", notes="",
                                  flags="exact label conflict with other" if i else ""))
            progress=root/"progress.csv"
            make_review_template(queue,progress)
            captured=[]
            with patch("IPython.display.display",side_effect=lambda widget: captured.append(widget)):
                show_review(root,queue,progress)
            ui=captured[0]
            status,content,confirmed,actions=ui.children
            accept,save,previous,next_button=actions.children
            accept.click()
            self.assertTrue(all(not r["decision"] for r in read_csv(progress)))
            confirmed.value=True
            accept.click()
            reviewed=read_csv(progress)
            self.assertEqual(reviewed[0]["decision"],"positive")
            self.assertEqual(reviewed[1]["decision"],"")
            conflict_card=content.children[0].children[1]
            conflict_choice=conflict_card.children[3]
            conflict_note=conflict_card.children[4]
            conflict_choice.value="exclude"
            conflict_note.value="Manually reviewed conflicting copy."
            save.click()
            self.assertEqual(read_csv(progress)[1]["decision"],"exclude")
