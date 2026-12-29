"""Fine-tune one YOLO11n-seg model and select its operating point on validation."""
import argparse
import json
import shutil
from pathlib import Path

import yaml

from src.data import sha256, verify_release
from src.evaluate import evaluate_records, release_records
from src.predict import load_model


def train_segmenter(release, output, config, seed=212, resume=False):
    import torch
    from ultralytics import YOLO, __version__
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab before training.")
    release, output = Path(release), Path(output)
    info = verify_release(release)
    spec = dict(manifest_sha256=info["manifest_sha256"],weights="yolo11n-seg.pt",
                seed=seed,config=config,ultralytics_version=__version__)
    output.mkdir(parents=True,exist_ok=True)
    run_config = output/"run-config.json"
    if run_config.exists() and json.loads(run_config.read_text()) != spec:
        raise ValueError("Existing model run uses different data, settings or package version")
    run_config.write_text(json.dumps(spec,indent=2))
    if (output/"selection.json").exists():
        old = json.loads((output/"selection.json").read_text())
        if old["checkpoint_sha256"] != sha256(output/"best.pt"):
            raise ValueError("Existing selected model changed")
        return old
    run = output/"training"
    finished = output/"training-complete.json"
    if not finished.exists():
        if run.exists():
            checkpoint = run/"weights"/"last.pt"
            if not resume or not checkpoint.exists():
                raise RuntimeError("Training output exists. Explicitly request resume if last.pt is available.")
            model = YOLO(str(checkpoint))
            model.train(resume=True,device=0)
        else:
            model = YOLO("yolo11n-seg.pt")
            model.train(data=str(release/"segmentation"/"data.yaml"),project=str(output),name="training",
                        device=0,imgsz=config["size"],batch=config["batch"],epochs=config["epochs"],
                        patience=config["patience"],workers=2,seed=seed,deterministic=True,
                        mosaic=.25,close_mosaic=3,degrees=5,fliplr=.5,flipud=0,
                        overlap_mask=False,copy_paste=0,plots=True)
        best = Path(model.trainer.best)
        if not best.exists():
            raise FileNotFoundError(best)
        shutil.copyfile(best,output/"best.pt")
        finished.write_text(json.dumps({"checkpoint_sha256":sha256(output/"best.pt"),
                                       "torch_version":torch.__version__,
                                       "gpu":torch.cuda.get_device_name(0)},indent=2))
    elif json.loads(finished.read_text())["checkpoint_sha256"] != sha256(output/"best.pt"):
        raise ValueError("Training checkpoint differs from saved completion record")
    model = load_model(output/"best.pt")
    records = release_records(release,"val")
    sweep = []
    for conf in config["confidence_candidates"]:
        summary,_ = evaluate_records(model,records,release,config["size"],conf,config["nms"],
                                     config["match_iou"],0)
        sweep.append(dict(confidence=conf,nms=config["nms"],**summary))
    choice = max(sweep,key=lambda r:((r["mask_f1"] or 0),(r["recall"] or 0),-r["fp"]))
    point = {key:choice[key] for key in ("confidence","nms")}
    result = dict(task="segmentation",weights="yolo11n-seg.pt",selection_metric="Ultralytics validation fitness",
                  manifest_sha256=info["manifest_sha256"],checkpoint_sha256=sha256(output/"best.pt"),
                  image_size=config["size"],batch=config["batch"],match_iou=config["match_iou"],
                  operating_point=point,validation_sweep=sweep,ultralytics_version=__version__)
    (output/"selection.json").write_text(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--config",default="configs/config.yaml")
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    print(json.dumps(train_segmenter(args.release,args.output,config["yolo"],config["seed"],args.resume),indent=2))
