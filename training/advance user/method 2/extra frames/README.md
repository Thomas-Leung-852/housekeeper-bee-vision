# Housekeeper Bee Vision — How We Built the Training Pipeline

## Overview

Housekeeper Bee Vision is a custom object detection model built on top of [YOLOv8](https://docs.ultralytics.com/models/yolov8/) (You Only Look Once, version 8). Instead of training from scratch, we used **transfer learning** — starting from a pre-trained model and teaching it to recognize our own classes step by step.

---

## Pipeline Overview

The diagram below shows the full training cycle — from raw video all the way to a deployable model, including how we loop back to add new classes over time.

```mermaid
flowchart TD
    A([🎥 Record Video 
    per Class]) --> B[Extract Frames
    exctra-frames.py]
    B --> C[Label Images
     LabelImg ]
    C --> D[Prepare dataset 
    data.yaml]

    D --> E{First Run?}

    E -- Yes --> F[Load yolov8n.pt 
    Pre-trained on COCO 
    80 common objects]
    E -- No --> G[Load best.pt\n 
    from previous version]

    F --> H[🏋️ Train Model 
    train.py 
    50 epochs / imgsz 640]
    G --> H

    H --> I[Evaluate Results 
    mAP / Precision / Recall]

    I --> J{Good Enough?}
    J -- No --> K[Review Labels 
    Add More Images]
    K --> H

    J -- Yes --> L([💾 Save best.pt 
    new version])

    L --> M{More Classes 
    to Add?}
    M -- Yes --> A
    M -- No --> N([🚀 Deploy Model])
```

---

## Step 1 — Collect Training Data from Video

Rather than taking hundreds of photos by hand, we recorded short video clips for each class. A Python script ([`exctra-frames.py`](./exctra-frames.py)) then automatically extracts evenly-spaced frames as JPEG images.

```python
# Example: extract ~50 frames from a video
interval = int(get_total_frames(video_path) / 50)
extract_frames(video_path, output_folder, interval)
```

> 💡 **Why video?** It's faster to record 30 seconds of footage than to manually capture 50 individual photos, and the frames naturally capture different angles and lighting conditions.

**Reference:** [OpenCV VideoCapture docs](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)

---

## Step 2 — Label the Images

After extraction, images need to be annotated (draw bounding boxes around objects and assign class labels). A popular free tool for this is [LabelImg](https://github.com/HumanSignal/labelImg) or [Roboflow](https://roboflow.com/).

The labels are saved in YOLO format (`.txt` files alongside each image) and organized with a `data.yaml` config file.

> 📌 **Tip:** Even 50–100 well-labelled images per class can be enough to get a solid result with transfer learning.

---

## Step 3 — Train the Model (First Run)

For the very first training run, we start from the official **YOLOv8 Nano** pre-trained weights (`yolov8n.pt`). This model was already trained on the [COCO dataset](https://cocodataset.org/) (80 common objects), so it already understands edges, shapes, and textures — we just need to fine-tune it for our specific classes.

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # start from the official pre-trained weights
model.train(data="./dataset_images/v1.0/data.yaml", epochs=50, imgsz=640)
```

After training completes, the best result is saved to `runs/detect/.../weights/best.pt`.

**Reference:** [Ultralytics Train Docs](https://docs.ultralytics.com/modes/train/)

---

## Step 4 — Add New Classes with Incremental Training

As we identify more things to detect, we repeat the process — but instead of starting from `yolov8n.pt` again, we load the **best checkpoint from the previous version**. This way, the model keeps what it already learned while picking up the new classes.

```python
model = YOLO("./runs/detect/housekeeper-bee/v1.1/weights/best.pt")  # continue from last version
model.train(data="./dataset_images/v1.2/data.yaml", epochs=50, imgsz=640)
```

> ⚠️ **Important:** When adding new classes, re-include images of the *old* classes too in the new dataset. Otherwise the model may "forget" them — this is called [catastrophic forgetting](https://en.wikipedia.org/wiki/Catastrophic_interference).

The cycle looks like this:

```
Record video → Extract frames → Label images → Train → best.pt
                                                          ↓
                                              Add new class & repeat
```

---

## Summary

| Step | Tool / Script | Output |
|------|--------------|--------|
| Record video per class | Camera | `.MOV` / `.MP4` file |
| Extract frames | `exctra-frames.py` (OpenCV) | JPEG images |
| Label images | LabelImg / Roboflow | YOLO `.txt` labels + `data.yaml` |
| First training run | `train.py` + `yolov8n.pt` | `v1.x/weights/best.pt` |
| Incremental training | `train.py` + previous `best.pt` | Updated `best.pt` |

---

## Useful References

- 📖 [YOLOv8 Official Docs](https://docs.ultralytics.com/)
- 🏷️ [LabelImg — Image Annotation Tool](https://github.com/HumanSignal/labelImg)
- 🌐 [Roboflow — Dataset Management & Labelling](https://roboflow.com/)
- 📦 [COCO Dataset (pre-training base)](https://cocodataset.org/)
- 🎥 [OpenCV VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html)
- 🧠 [Transfer Learning Explained (Towards Data Science)](https://towardsdatascience.com/a-comprehensive-hands-on-guide-to-transfer-learning-with-real-world-applications-in-deep-learning-212bf3b2f27a)
