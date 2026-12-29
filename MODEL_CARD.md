# Model card

RoadCheck AI uses Model 1, the student's selected one-class Ultralytics YOLO11n-seg checkpoint initialized from `yolo11n-seg.pt` and fine-tuned in Colab from the reviewed, group-separated release (`prepared-capstone-r1`) with seed 212. The selected checkpoint SHA-256 is `bb5039d4a9a124c5fcd15a8349478c10fabd1234e64ce3ad7f74591c5e326bc8`. The original 640-pixel deployment settings are confidence 0.15 and NMS IoU 0.6. Ultralytics 8.3.159 was used for training and deployment.

The model returns instance masks, confidence estimates and union coverage of image pixels. Lighting, shadow, road texture, viewing angle and unfamiliar roads can cause errors. Visible pixel coverage cannot establish physical pothole dimensions, depth or road safety. The separate verified clear-road test evaluates false alarms without affecting training or threshold selection.

On 54 independent test images the model achieved mask AP50 39.43%, AP50–95 20.54%, precision 23.96% and recall 42.59%. It produced at least one false detection on 15 of 19 verified clear-road images. See [results](reports/results.md) for the full comparison.

An FP32 ONNX export was verified locally against the original checkpoint on eight real photos, including clear-road images. It uses fixed 640 × 640 RGB input; the browser restores instance masks to original-image resolution and reports union coverage. The original model and export are provided for open-source educational use under AGPL-3.0, with accompanying corresponding source. See [web instructions](web/README.md), [checkpoints](models/README.md) and the [licensing review](LICENSING.md).
