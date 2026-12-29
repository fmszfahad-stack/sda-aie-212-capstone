# Add this new code cell after section 9 of your existing RoadCheck notebook.
from google.colab import files
from pathlib import Path
import io, json, sys, tempfile, zipfile
import importlib

HOME = Path(input("Enter the root folder containing your own saved project data: ")).expanduser()
PROJECT = HOME/"source-capstone-v1"
BASELINE_RELEASE = HOME/"data"/"prepared-capstone-r1"
NEW_RELEASE = HOME/"data"/"prepared-capstone-r2"
DEVELOPMENT = HOME/"data"/"hrp4k-development-v1"
NEGATIVE_TEST = HOME/"data"/"negative-eval-hrp4k-v1"
AUDIT = HOME/"artifacts"/"audit-v2"
assert (PROJECT/"src"/"train.py").is_file()
for folder in (BASELINE_RELEASE, NEGATIVE_TEST, HOME/"artifacts"/"capstone-model", HOME/"artifacts"/"capstone-model-v2"):
    assert folder.is_dir(), f"Missing existing project folder: {folder}"

if not (DEVELOPMENT/"manifest.csv").is_file() or not (PROJECT/"src"/"controlled.py").is_file():
    assert not DEVELOPMENT.exists(), "An incomplete development folder exists; preserve it and ask for help."
    print("Upload roadcheck_controlled_experiment.zip")
    bundle_name = "roadcheck_controlled_experiment.zip"
    uploaded = files.upload()
    assert bundle_name in uploaded
    with tempfile.TemporaryDirectory(dir=HOME/"data") as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(io.BytesIO(uploaded[bundle_name])) as archive:
            assert "src/controlled.py" in archive.namelist()
            assert "development/manifest.csv" in archive.namelist()
            for name in archive.namelist():
                assert name == "src/controlled.py" or name.startswith("development/")
                assert (staging/name).resolve().is_relative_to(staging.resolve())
            archive.extractall(staging)
        code = staging/"src"/"controlled.py"
        destination = PROJECT/"src"/"controlled.py"
        if destination.exists():
            assert destination.read_bytes() == code.read_bytes(), "A different controlled module already exists."
        else:
            import shutil
            shutil.copyfile(code,destination)
        (staging/"development").rename(DEVELOPMENT)

sys.path.insert(0,str(PROJECT))
import src.controlled as controlled
assert Path(controlled.__file__).resolve().is_relative_to(PROJECT.resolve())
controlled = importlib.reload(controlled)
release_info = controlled.build_release(
    BASELINE_RELEASE, DEVELOPMENT, NEGATIVE_TEST,
    AUDIT/"capstone-fingerprints.json", NEW_RELEASE)
print(json.dumps(release_info["counts"],indent=2))
print("Immutable test signature:", release_info["independent_test_signature"])
print("Ready for controlled training. Baseline and old checkpoints retained.")
