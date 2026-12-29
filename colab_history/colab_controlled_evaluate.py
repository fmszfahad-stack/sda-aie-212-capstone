# Run after v3 training and validation selection are complete.
from pathlib import Path
import sys, json, torch
import pandas as pd
from IPython.display import display

HOME = Path(input("Enter the root folder containing your own saved project data: ")).expanduser()
PROJECT = HOME/"source-capstone-v1"
sys.path.insert(0,str(PROJECT))
from src.controlled import compare_reports
from src.evaluate import evaluate_test, evaluate_negatives

NEW_RELEASE = HOME/"data"/"prepared-capstone-r2"
NEW_MODEL = HOME/"artifacts"/"capstone-model-v3"
assert (NEW_MODEL/"selection.json").is_file(), "Finish training and selecting the validation threshold first."
device = 0 if torch.cuda.is_available() else "cpu"
report_v3 = evaluate_test(NEW_RELEASE,NEW_MODEL,HOME/"artifacts"/"capstone-test-v3",device)
negative_v3 = evaluate_negatives(HOME/"data"/"negative-eval-hrp4k-v1",NEW_MODEL,
    HOME/"artifacts"/"capstone-negative-test-v3",device=device,release=NEW_RELEASE)
print("Controlled test results:", json.dumps(report_v3["metrics"],indent=2))
print("Controlled negative results:", json.dumps(negative_v3["metrics"],indent=2))
comparison = pd.DataFrame(compare_reports(HOME))
display(comparison)
print("Saved comparison:", HOME/"artifacts"/"capstone-comparison-v3.csv")
