"""Independent mask evaluation, error examples, and separate negative-image checks."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from src.data import (parse_polygons, read_csv, sha256, verify_release,
                      write_csv)
from src.metrics import mask_scores, match_predictions, union_coverage
from src.predict import draw_masks, load_model, predict_masks


def target_masks(label, size):
    masks = []
    for polygon in parse_polygons(Path(label).read_text(), size):
        image = Image.new("1", size)
        ImageDraw.Draw(image).polygon([(x*(size[0]-1), y*(size[1]-1)) for x,y in polygon], fill=1)
        masks.append(np.asarray(image, dtype=bool))
    return masks


def image_metrics(predictions, targets, scores, shape, match_iou=.5):
    pairs = match_predictions(predictions, targets, scores,
                              overlap=lambda a,b: mask_scores(a,b)[0], threshold=match_iou)
    pred_union = np.zeros(shape, dtype=bool)
    target_union = np.zeros(shape, dtype=bool)
    for mask in predictions:
        pred_union |= mask
    for mask in targets:
        target_union |= mask
    # Empty-empty is reported as a separate outcome instead of inflating IoU.
    iou = mask_scores(pred_union,target_union)[0] if (pred_union | target_union).any() else None
    return dict(tp=len(pairs),fp=len(predictions)-len(pairs),fn=len(targets)-len(pairs),
                targets=len(targets),predictions=len(predictions),image_mask_iou=iou,
                mean_matched_mask_iou=float(np.mean([p[2] for p in pairs])) if pairs else None,
                target_coverage_pct=union_coverage(targets,shape),
                predicted_coverage_pct=union_coverage(predictions,shape),
                true_negative_image=not len(predictions) and not len(targets))


def summarize(details):
    if not details:
        raise ValueError("No evaluated images")
    tp,fp,fn = (sum(r[key] for r in details) for key in ("tp","fp","fn"))
    ious = [r["image_mask_iou"] for r in details if r["image_mask_iou"] is not None]
    negatives = [r for r in details if r["targets"] == 0]
    return dict(images=len(details),tp=tp,fp=fp,fn=fn,
                precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                mask_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                mean_image_mask_iou=float(np.mean(ious)) if ious else None,
                iou_images=len(ious), empty_empty=sum(r["true_negative_image"] for r in details),
                coverage_mae_pp=float(np.mean([abs(r["target_coverage_pct"]-r["predicted_coverage_pct"]) for r in details])),
                negative_images=len(negatives), negative_images_with_false_positives=sum(r["fp"]>0 for r in negatives),
                negative_image_false_positive_rate=(sum(r["fp"]>0 for r in negatives)/len(negatives) if negatives else None))


def comparison_image(image, targets, predictions, boxes, scores):
    panels = [image, draw_masks(image,targets,color=(50,180,110)),
              draw_masks(image,predictions,boxes,scores)]
    for panel in panels:
        panel.thumbnail((420,420))
    combined = Image.new("RGB",(sum(p.width for p in panels), max(p.height for p in panels)+28),"white")
    x = 0
    draw = ImageDraw.Draw(combined)
    for panel, title in zip(panels,("Original","Reference","RoadCheck prediction")):
        draw.text((x+5,6),title,fill="black")
        combined.paste(panel,(x,28))
        x += panel.width
    return combined


def evaluate_records(model, records, root, size, confidence, nms, match_iou=.5,
                     device="cpu", examples=None):
    """Each record includes the image and its reference label relative to root."""
    details = []
    root = Path(root)
    if examples is not None:
        examples = Path(examples)
        examples.mkdir(parents=True,exist_ok=True)
    failure_count = 0
    for row in records:
        image, masks, scores, boxes = predict_masks(model, root/row["prepared_path"],size,confidence,nms,device)
        targets = target_masks(root/row["prepared_label_path"], image.size)
        entry = dict(image_id=row["image_id"], **image_metrics(masks,targets,scores,(image.height,image.width),match_iou))
        failed = entry["fp"] or entry["fn"] or (entry["image_mask_iou"] is not None and entry["image_mask_iou"] < .5)
        if examples is not None and (len(details) < 3 or (failed and failure_count < 12)):
            comparison_image(image,targets,masks,boxes,scores).save(examples/(row["image_id"]+".jpg"))
            failure_count += bool(failed)
        details.append(entry)
    return summarize(details),details


def release_records(release, split):
    rows = [r for r in read_csv(Path(release)/"manifest.csv") if r["split"] == split]
    return rows


def evaluate_test(release, model_dir, output, device="cpu"):
    release, model_dir, output = map(Path,(release,model_dir,output))
    release_info = verify_release(release)
    selection = json.loads((model_dir/"selection.json").read_text())
    if selection["manifest_sha256"] != release_info["manifest_sha256"]:
        raise ValueError("Model was selected on a different dataset release")
    checkpoint = model_dir/"best.pt"
    if sha256(checkpoint) != selection["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed after validation selection")
    if (output/"test-report.json").exists():
        report = json.loads((output/"test-report.json").read_text())
        if (report["manifest_sha256"],report["checkpoint_sha256"]) != (
            selection["manifest_sha256"],selection["checkpoint_sha256"]):
            raise ValueError("Existing test report is for a different model or release")
        return report
    output.mkdir(parents=True,exist_ok=True)
    model = load_model(checkpoint)
    point = selection["operating_point"]
    records = release_records(release,"test")
    summary,details = evaluate_records(model,records,release,selection["image_size"],
        point["confidence"],point["nms"],selection["match_iou"],device,output/"examples")
    measured = model.val(data=str(release/"segmentation"/"data.yaml"),split="test",
                        imgsz=selection["image_size"],batch=selection["batch"],conf=.001,
                        iou=point["nms"],device=device,plots=True,project=str(output),
                        name="ultralytics",exist_ok=True,verbose=False)
    summary.update(mask_map50=float(measured.seg.map50),mask_map50_95=float(measured.seg.map))
    write_csv(output/"test-images.csv",details)
    report = dict(manifest_sha256=selection["manifest_sha256"],checkpoint_sha256=selection["checkpoint_sha256"],
                  split="test",operating_point=point,match_iou=selection["match_iou"],
                  ap_confidence_floor=.001,metrics=summary)
    (output/"test-report.json").write_text(json.dumps(report,indent=2))
    return report


def evaluate_negatives(negative_root, model_dir, output, device="cpu", release=None):
    """Evaluate only manually verified clear photos in an independent directory."""
    from src.negatives import verify_negative_set
    negative_root, model_dir, output = map(Path,(negative_root,model_dir,output))
    records = verify_negative_set(negative_root,release)
    settings = json.loads((model_dir/"selection.json").read_text())
    if release is not None and verify_release(release)["manifest_sha256"] != settings["manifest_sha256"]:
        raise ValueError("Model and release differ")
    weights = model_dir/"best.pt"
    if sha256(weights) != settings["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed after validation selection")
    model = load_model(weights)
    point = settings["operating_point"]
    summary,details = evaluate_records(model,records,negative_root,settings["image_size"],
        point["confidence"],point["nms"],settings["match_iou"],device,output/"examples")
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"negative-images.csv",details)
    report = dict(metrics=summary,operating_point=point,checkpoint_sha256=settings["checkpoint_sha256"],
                  negative_manifest_sha256=sha256(negative_root/"manifest.csv"))
    (output/"negative-report.json").write_text(json.dumps(report,indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--negative-root")
    args = parser.parse_args()
    if args.negative_root:
        report = evaluate_negatives(args.negative_root,args.model_dir,args.output,args.device,args.release)
    else:
        report = evaluate_test(args.release,args.model_dir,args.output,args.device)
    print(json.dumps(report,indent=2))
