# Run after the preparation cell succeeds. Use a GPU runtime.
import importlib.metadata, json, subprocess, sys, torch
from pathlib import Path

HOME = Path(input("Enter the root folder containing your own saved project data: ")).expanduser()
PROJECT = HOME/"source-capstone-v1"
sys.path.insert(0,str(PROJECT))
NEW_RELEASE = HOME/"data"/"prepared-capstone-r2"
NEW_MODEL = HOME/"artifacts"/"capstone-model-v3"
assert (NEW_RELEASE/"RELEASE.json").exists(), "Run controlled preparation first."
assert torch.cuda.is_available(), "Select a GPU in Colab."
try:
    current = importlib.metadata.version("ultralytics")
except importlib.metadata.PackageNotFoundError:
    current = None
if current != "8.3.159":
    subprocess.check_call([sys.executable,"-m","pip","install","-q","-r",str(PROJECT/"requirements.txt")])

from src.train import train_segmenter
baseline_spec = json.loads((HOME/"artifacts"/"capstone-model"/"run-config.json").read_text())
assert baseline_spec["weights"] == "yolo11n-seg.pt" and baseline_spec["seed"] == 212
assert baseline_spec["config"]["epochs"] == 20 and baseline_spec["config"]["patience"] == 5
# Repeat the first experiment's configuration; the only intended change is data.
RESUME_INTERRUPTED_V3 = False
selection_v3 = train_segmenter(NEW_RELEASE,NEW_MODEL,baseline_spec["config"],
                               baseline_spec["seed"],RESUME_INTERRUPTED_V3)
print(json.dumps(selection_v3,indent=2))
# The operating point is selected by F1 on mixed positive/negative validation
# using the baseline's predefined confidence candidates; test remains unopened.
