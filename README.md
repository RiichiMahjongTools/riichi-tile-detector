# Riichi Tile Detector

YOLO11n training and export workspace for a 37-class riichi mahjong tile
detector. The repository includes the data preparation scripts, training
configuration, class list, and an ONNX export that leaves NMS to the client.

## Model

The current exported model is:

```text
models/riichi-37-yolo11n-640.onnx
```

Export details:

- architecture: Ultralytics YOLO11n detect
- input: `1x3x640x640` BCHW
- output: `output0 [1, 41, 8400]`
- classes: 37 riichi tile faces
- NMS: disabled; clients must decode, run NMS, and sort detections
- opset: 20

Validation on the merged validation split:

```text
precision: 0.924
recall:    0.870
mAP50:     0.931
mAP50-95:  0.759
```

Red-five validation recall still needs more data, especially `0s`:

```text
0m recall: 0.807
0p recall: 0.813
0s recall: 0.708
```

## Classes

The fixed class order is stored in [`models/classes.txt`](models/classes.txt).
`0m`, `0p`, and `0s` are red fives; ordinary fives remain `5m`, `5p`, and
`5s`.

## Data

The training dataset is built from four Roboflow exports:

- Riichi-Mahjong
- mahjong-ocr
- Mahjong_Combined_Dataset
- mahjong image detection

Raw and merged datasets are intentionally not committed. Set
`ROBOFLOW_API_KEY` only in the shell process used for downloading.

## Rebuild

```powershell
.\scripts\bootstrap_training.ps1
$env:ROBOFLOW_API_KEY = "..."
.\.venv\Scripts\python.exe scripts\download_roboflow_datasets.py
.\.venv\Scripts\python.exe scripts\merge_riichi_37.py --overwrite
.\scripts\start_training.ps1
```

Export a no-NMS ONNX model:

```powershell
.\.venv\Scripts\yolo.exe export `
  model=runs/mahjong/riichi-37-yolo11n-640/weights/best.pt `
  format=onnx `
  imgsz=640 `
  simplify=True `
  nms=False
```
