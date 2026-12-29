"""Export the validation-selected segmenter and inspect its actual ONNX contract."""
import json
import shutil
import time
from pathlib import Path

import numpy as np

from src.data import read_csv, sha256
from src.metrics import match_predictions, box_iou, mask_scores, union_coverage


def inspect_contract(model_path):
    import onnxruntime as ort
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or inputs[0].type != "tensor(float)" or inputs[0].shape != [1,3,640,640]:
        raise ValueError("Unexpected input contract; inspect exporter")
    prototypes = [out for out in outputs if len(out.shape) == 4]
    predictions = [out for out in outputs if len(out.shape) == 3]
    if len(outputs)!=2 or len(prototypes)!=1 or len(predictions)!=1:
        raise ValueError("Unexpected YOLO segmentation output arrangement")
    proto, pred = prototypes[0], predictions[0]
    if not all(isinstance(n,int) and n>0 for n in pred.shape+proto.shape):
        raise ValueError("Expected fixed output shapes")
    if pred.shape[0]!=1 or proto.shape[0]!=1 or pred.shape[1] != 5+proto.shape[1]:
        raise ValueError("Expected 4 box channels + 1 class score + mask coefficients")
    return dict(input_name=inputs[0].name,input_shape=inputs[0].shape,
                predictions_name=pred.name,predictions_shape=pred.shape,
                prototypes_name=proto.name,prototypes_shape=proto.shape,
                runtime_metadata=session.get_modelmeta().custom_metadata_map)


def export_segmenter(release, selected, destination, sample_count=12):
    from ultralytics import YOLO, __version__
    import onnxruntime as ort
    release, selected, destination = map(Path,(release,selected,destination))
    selection = json.loads((selected/"selection.json").read_text())
    manifest_sha = json.loads((release/"RELEASE.json").read_text())["manifest_sha256"]
    if selection["task"]!="segmentation" or selection["manifest_sha256"]!=manifest_sha:
        raise ValueError("Segmenter checkpoint and release mismatch")
    destination.mkdir(parents=True,exist_ok=False)
    checkpoint=selected/"best.pt"
    model=YOLO(str(checkpoint))
    exported=model.export(format="onnx",imgsz=640,batch=1,opset=17,dynamic=False,
                          half=False,simplify=False,nms=False,device="cpu")
    model_path=destination/"model.onnx"
    shutil.copyfile(exported,model_path)
    contract=inspect_contract(model_path)
    op=selection["operating_point"]
    records=[r for r in read_csv(release/"manifest.csv") if r["split"]=="val"][:sample_count]
    if not records:
        raise ValueError("No validation images for parity")
    engine=YOLO(str(model_path),task="segment")
    args=dict(imgsz=640,conf=op["confidence"],iou=op["nms"],device="cpu",rect=False,
              retina_masks=True,verbose=False,max_det=300)
    def run(wrapper,path):
        start=time.perf_counter()
        prediction=wrapper.predict(str(path),**args)[0]
        return prediction,(time.perf_counter()-start)*1000
    first=release/records[0]["prepared_path"]
    for _ in range(3):
        run(model,first)
        run(engine,first)
    rows=[]
    for row in records:
        a,pt_ms=run(model,release/row["prepared_path"])
        b,onnx_ms=run(engine,release/row["prepared_path"])
        boxes_a,boxes_b=a.boxes.xyxy.cpu().numpy(),b.boxes.xyxy.cpu().numpy()
        scores_a,scores_b=a.boxes.conf.cpu().numpy(),b.boxes.conf.cpu().numpy()
        masks_a=a.masks.data.cpu().numpy().astype(bool) if a.masks is not None else []
        masks_b=b.masks.data.cpu().numpy().astype(bool) if b.masks is not None else []
        pairs=match_predictions(boxes_a,boxes_b,scores_a,threshold=.95)
        mask_ious=[mask_scores(masks_a[i],masks_b[j])[0] for i,j,_ in pairs]
        confidence_diff=[float(abs(scores_a[i]-scores_b[j])) for i,j,_ in pairs]
        shape=tuple(a.orig_shape)
        rows.append(dict(image_id=row["image_id"],pt_count=len(boxes_a),onnx_count=len(boxes_b),
            matches=len(pairs),min_mask_iou=min(mask_ious,default=None),
            max_score_delta=max(confidence_diff,default=None),
            coverage_delta_pp=abs(union_coverage(masks_a,shape)-union_coverage(masks_b,shape)),
            pytorch_ms=pt_ms,onnx_ms=onnx_ms))
    passed=all(r["pt_count"]==r["onnx_count"]==r["matches"] and
               (r["min_mask_iou"] is None or r["min_mask_iou"]>=.95) and
               (r["max_score_delta"] is None or r["max_score_delta"]<=.001) and
               r["coverage_delta_pp"]<=.2 for r in rows)
    timing={key:{f"p{p}":float(np.percentile([r[key] for r in rows],p)) for p in (50,95,99)}
            for key in ("pytorch_ms","onnx_ms")}
    report=dict(python_postprocessing_parity_passed=passed,images=len(rows),rows=rows,
                warmups=3,device="CPU",timing_ms=timing,onnx_bytes=model_path.stat().st_size,
                note="Initial Python parity check. Browser parity and full benchmark pending.")
    (destination/"python-parity.json").write_text(json.dumps(report,indent=2))
    metadata=dict(contract,format="yolo11-seg-raw",class_names=["pothole"],
                  imgsz=640,confidence=op["confidence"],nms=op["nms"],mask_threshold=.5,
                  letterbox_fill=114,max_detections=300,manifest_sha256=manifest_sha,
                  checkpoint_sha256=sha256(checkpoint),model_sha256=sha256(model_path),
                  ultralytics_version=__version__,onnxruntime_version=ort.__version__,
                  python_postprocessing_parity_passed=passed,browser_parity_verified=False)
    (destination/"metadata.json").write_text(json.dumps(metadata,indent=2))
    return report
