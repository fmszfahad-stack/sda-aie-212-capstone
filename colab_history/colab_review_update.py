# Paste this cell into section 3 of the existing Colab notebook and run it.
from google.colab import files, output
from pathlib import Path
import importlib, io, json, sys, zipfile
import yaml

HOME = Path(input("Enter the root folder containing your own saved project data: ")).expanduser()
PROJECT = HOME/"source-capstone-v1"
ROOT = HOME/"data"/"converted-potdet-v2-yolo"
AUDIT = HOME/"artifacts"/"audit-v2"
assert (PROJECT/"src"/"review.py").is_file()
assert all((AUDIT/name).is_file() for name in (
    "source-audit.csv","source-summary.json","capstone-review-queue.csv",
    "capstone-review-progress.csv","capstone-fingerprints.json"))

uploaded = files.upload()
name = "roadcheck_review_update.zip"
assert name in uploaded, f"Choose {name}"
with zipfile.ZipFile(io.BytesIO(uploaded[name])) as archive:
    assert archive.namelist() == ["src/review.py"], "Unexpected update contents"
    destination = PROJECT/"src"/"review.py"
    backup = destination.with_name("review_before_sample.py")
    if not backup.exists():
        backup.write_bytes(destination.read_bytes())
    temporary = destination.with_suffix(".tmp")
    temporary.write_bytes(archive.read("src/review.py"))
    temporary.replace(destination)

sys.path.insert(0,str(PROJECT))
import src.review as review_module
assert Path(review_module.__file__).resolve().is_relative_to(PROJECT.resolve()), "Restart runtime and rerun this cell."
review_module = importlib.reload(review_module)
from src.review import sampled_review_queue, show_review, plan_release, freeze_release
from src.data import read_csv, sha256, write_csv

config = yaml.safe_load((PROJECT/"configs/config.yaml").read_text())
rows = read_csv(AUDIT/"source-audit.csv")
summary = json.loads((AUDIT/"source-summary.json").read_text())
queue = read_csv(AUDIT/"capstone-review-queue.csv")
progress = AUDIT/"capstone-review-progress.csv"
cached = json.loads((AUDIT/"capstone-fingerprints.json").read_text())
assert cached["audit_sha256"] == sha256(AUDIT/"source-audit.csv")
fingerprints = cached["fingerprints"]
assert set(fingerprints) == {r["image_id"] for r in rows}
sample = sampled_review_queue(rows,queue,progress,fingerprints,config["seed"],config["dataset"]["near_duplicate_distance"])
write_csv(AUDIT/"capstone-sampled-review.csv",sample)
output.enable_custom_widget_manager()
show_review(ROOT,sample,progress,page_size=10)
