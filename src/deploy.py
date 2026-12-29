"""Export the selected checkpoint and create private, real-image parity evidence."""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import load_rgb, sha256
from src.export import inspect_contract
from src.metrics import mask_scores, match_predictions, union_coverage
from src.predict import load_model, predict_masks

MODEL1_SHA256 = "bb5039d4a9a124c5fcd15a8349478c10fabd1234e64ce3ad7f74591c5e326bc8"


def export_model1(weights, selection_path, images, destination):
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO, __version__

    weights, selection_path, destination = map(Path, (weights, selection_path, destination))
    settings = json.loads(selection_path.read_text())
    if sha256(weights) != MODEL1_SHA256 or settings["checkpoint_sha256"] != MODEL1_SHA256:
        raise ValueError("Model 1 checkpoint or selection settings differ from the selected run")
    if settings["task"] != "segmentation" or settings["image_size"] != 640:
        raise ValueError("Unexpected selected model configuration")
    if len(images) < 2:
        raise ValueError("Use at least two real road images")
    destination.mkdir(parents=True, exist_ok=False)
    cases_dir = destination / "cases"
    cases_dir.mkdir()
    torch.set_num_threads(4)
    model = load_model(weights)
    # Export from a temporary copy so the original checkpoint directory is never modified.
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        import shutil
        local = Path(temporary) / "selected.pt"
        shutil.copyfile(weights, local)
        exported = YOLO(str(local)).export(format="onnx", imgsz=640, batch=1, opset=17,
            dynamic=False, half=False, simplify=False, nms=False, device="cpu")
        model_path = destination / "model.onnx"
        shutil.copyfile(exported, model_path)
    contract = inspect_contract(model_path)
    engine = YOLO(str(model_path), task="segment")
    point = settings["operating_point"]

    def run(wrapper, path):
        start = time.perf_counter()
        result = predict_masks(wrapper, path, settings["image_size"],
                               point["confidence"], point["nms"], "cpu")
        return result, (time.perf_counter() - start) * 1000

    cases = []
    for index, image_path in enumerate(map(Path, images)):
        # Lossless RGB copies give both runtimes the same decoded input pixels.
        photo = cases_dir / f"road-{index + 1:02d}.png"
        load_rgb(image_path).save(photo)
        cases.append((image_path, photo))
    for _ in range(3):
        run(model, cases[0][1])
        run(engine, cases[0][1])

    rows = []
    for image_path, photo in cases:
        (image, masks_a, scores_a, boxes_a), pt_ms = run(model, photo)
        (_, masks_b, scores_b, boxes_b), onnx_ms = run(engine, photo)
        pairs = match_predictions(boxes_a, boxes_b, scores_a, threshold=.95)
        mask_ious = [mask_scores(masks_a[i], masks_b[j])[0] for i, j, _ in pairs]
        score_delta = [abs(scores_a[i] - scores_b[j]) for i, j, _ in pairs]
        shape = (image.height, image.width)
        coverage_a, coverage_b = union_coverage(masks_a, shape), union_coverage(masks_b, shape)
        union = np.zeros(shape, dtype=np.uint8)
        for mask in masks_a:
            union[mask] = 255
        mask_file = photo.with_name(photo.stem + "-mask.png")
        Image.fromarray(union).save(mask_file)
        rows.append(dict(source=image_path.name, source_sha256=sha256(image_path),
            image=photo.name, image_sha256=sha256(photo), mask=mask_file.name,
            width=image.width, height=image.height, pt_count=len(scores_a), onnx_count=len(scores_b),
            matches=len(pairs), min_mask_iou=min(mask_ious, default=None),
            max_score_delta=max(score_delta, default=None), coverage_delta_pp=abs(coverage_a-coverage_b),
            coverage_pct=coverage_a, pytorch_ms=pt_ms, onnx_ms=onnx_ms,
            detections=[dict(box=box, score=score) for box, score in zip(boxes_a, scores_a)]))
    passed = all(r["pt_count"] == r["onnx_count"] == r["matches"] and
                 (r["min_mask_iou"] is None or r["min_mask_iou"] >= .95) and
                 (r["max_score_delta"] is None or r["max_score_delta"] <= .001) and
                 r["coverage_delta_pp"] <= .2 for r in rows)
    timing = {key: {f"p{p}": float(np.percentile([r[key] for r in rows], p)) for p in (50, 95)}
              for key in ("pytorch_ms", "onnx_ms")}
    report = dict(python_postprocessing_parity_passed=passed, images=len(rows), rows=rows,
                  warmups=3, device="CPU", timing_ms=timing, onnx_bytes=model_path.stat().st_size,
                  checkpoint_sha256=MODEL1_SHA256, model_sha256=sha256(model_path))
    (destination / "python-parity.json").write_text(json.dumps(report, indent=2))
    metadata = dict(contract, format="yolo11-seg-raw", class_names=["pothole"], imgsz=640,
        confidence=point["confidence"], nms=point["nms"], mask_threshold=.5, letterbox_fill=114,
        max_detections=300, manifest_sha256=settings["manifest_sha256"],
        checkpoint_sha256=MODEL1_SHA256, model_sha256=report["model_sha256"],
        ultralytics_version=__version__, onnxruntime_version=ort.__version__,
        python_postprocessing_parity_passed=passed, browser_parity_verified=False)
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # Fresh processes reproduce the CLI with real photos and an invalid file.
    positive = next((r for r in rows if r["pt_count"]), rows[0])
    zero = next((r for r in rows if not r["pt_count"]), None)
    other = zero or next(r for r in rows if r["image"] != positive["image"])
    checks = []
    for index, row in enumerate((positive, other), 1):
        output = destination / f"standalone-{index}"
        command = [sys.executable, "-m", "src.predict", "--weights", str(weights),
                   "--selection", str(selection_path), "--image", str(cases_dir / row["image"]),
                   "--output", str(output)]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        prediction = json.loads((output / "prediction.json").read_text())
        checks.append(dict(image=row["image"], count=prediction["count"],
            expected_count=row["pt_count"], coverage_pct=prediction["image_pixel_coverage_pct"],
            matched=prediction["count"] == row["pt_count"] and
                abs(prediction["image_pixel_coverage_pct"] - row["coverage_pct"]) <= .01))
    invalid = destination / "invalid.txt"
    invalid.write_text("This file is not an image.")
    command = [sys.executable, "-m", "src.predict", "--weights", str(weights), "--selection",
               str(selection_path), "--image", str(invalid), "--output", str(destination / "invalid-result")]
    rejected = subprocess.run(command, capture_output=True, text=True).returncode != 0
    (destination / "standalone-report.json").write_text(json.dumps(dict(checks=checks,
        invalid_rejected=rejected, zero_detection_tested=zero is not None), indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--images", nargs="+", required=True)
    args = parser.parse_args()
    result = export_model1(args.weights, args.selection, args.images, args.output)
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
