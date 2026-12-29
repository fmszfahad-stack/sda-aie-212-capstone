"""Run a saved RoadCheck segmenter on any readable road image."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from src.data import load_rgb
from src.metrics import union_coverage


def load_model(weights):
    weights = Path(weights)
    if not weights.is_file() or weights.suffix != ".pt":
        raise FileNotFoundError(f"Expected a trained RoadCheck .pt checkpoint: {weights}")
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if model.task != "segment" or list(model.names.values()) != ["pothole"]:
        raise ValueError("Expected the one-class RoadCheck segmentation checkpoint")
    return model


def predict_masks(model, source, size=640, confidence=.25, nms=.6, device="cpu"):
    image = load_rgb(source)
    result = model.predict(source=image, imgsz=size, conf=confidence, iou=nms,
                           device=device, retina_masks=True, rect=False, verbose=False)[0]
    scores = result.boxes.conf.cpu().tolist()
    boxes = result.boxes.xyxy.cpu().tolist()
    shape = (image.height, image.width)
    masks = result.masks.data.cpu().numpy().astype(bool) if result.masks is not None else []
    if len(masks) != len(scores) or len(boxes) != len(scores):
        raise ValueError("Segmentation result has inconsistent box and mask counts")
    if any(mask.shape != shape for mask in masks):
        raise ValueError("Model masks were not restored to original-image resolution")
    return image, masks, scores, boxes


def draw_masks(image, masks, boxes=None, scores=None, color=(235, 120, 50)):
    result = np.asarray(image.convert("RGB")).copy()
    combined = np.zeros(result.shape[:2], dtype=bool)
    for mask in masks:
        combined |= np.asarray(mask, dtype=bool)
    result[combined] = np.rint(result[combined]*.5 + np.asarray(color)*.5).astype(np.uint8)
    rendered = Image.fromarray(result)
    if boxes is not None:
        draw = ImageDraw.Draw(rendered)
        for box, score in zip(boxes, scores):
            draw.rectangle(box, outline=color, width=max(2, image.width//250))
            draw.text((max(0, box[0]), max(0, box[1]-13)), f"pothole {score:.2f}", fill=color)
    return rendered


def predict_image(image_path, weights, destination, selection=None, device="cpu"):
    """Write a mask overlay and JSON for a fresh input, including zero detections."""
    weights, destination = Path(weights), Path(destination)
    selection = Path(selection) if selection else weights.parent/"selection.json"
    settings = json.loads(selection.read_text())
    point = settings["operating_point"]
    from src.data import sha256
    if settings["checkpoint_sha256"] != sha256(weights):
        raise ValueError("Checkpoint and inference settings do not match")
    model = load_model(weights)
    image, masks, scores, boxes = predict_masks(model, image_path, settings["image_size"],
                                                point["confidence"], point["nms"], device)
    destination.mkdir(parents=True, exist_ok=True)
    overlay = destination/"prediction.png"
    draw_masks(image, masks, boxes, scores).save(overlay)
    report = dict(image=str(image_path), checkpoint_sha256=settings["checkpoint_sha256"],
                  count=len(scores), image_pixel_coverage_pct=union_coverage(masks, (image.height,image.width)),
                  detections=[dict(class_name="pothole",confidence=float(score),box_xyxy=box)
                              for box, score in zip(boxes,scores)], operating_point=point,
                  overlay=str(overlay))
    (destination/"prediction.json").write_text(json.dumps(report,indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--selection")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        report = predict_image(args.image,args.weights,args.output,args.selection,args.device)
    except (OSError, ValueError) as error:
        parser.exit(2, f"RoadCheck could not analyze the image: {error}\n")
    print(json.dumps(report, indent=2))
