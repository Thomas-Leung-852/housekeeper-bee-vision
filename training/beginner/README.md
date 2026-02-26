# Housekeeper Bee Vision — Model Training Guide

This guide walks you through setting up the environment, preparing your dataset, and training the Housekeeper Bee Vision model from scratch or continuing from a previous version.

---

## Requirements

- Python **3.9.x** is required
- Tested on **Python 3.9.13**

> ⚠️ Newer Python versions (3.10+) may cause compatibility issues with LabelImg. Stick to 3.9.x to avoid unexpected errors.

---

## Setup

### 1. Create a Virtual Environment

```bash
python -m venv training-env-39
```

### 2. Activate the Virtual Environment

```bash
# Windows
training-env-39\Scripts\activate

# macOS / Linux
source training-env-39/bin/activate
```

### 3. Install Dependencies

```bash
pip install ultralytics torch labelImg
```

---

## Label Your Images

Launch LabelImg to draw bounding boxes on your training images:

```bash
labelImg
```

> ⚠️ **Important:** Switch the label format to **YOLO** in LabelImg before you start labelling. This ensures the `.txt` files are in the correct format for training.

Each image will have a matching `.txt` label file saved alongside it. See the [Preparing Training Data](../preparing-training-data.md) guide for the full labelling workflow.

---

## Organise Your Dataset

Once labelling is done, organise your images and labels into `train` and `val` folders:

```
datasets/
└── v1/
    ├── data.yaml
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

A typical split is **80% train / 20% val**. Keep original (non-augmented) images in the `val` folder for a cleaner evaluation.

---

## Train the Model

### First Training Run (start from COCO pre-trained weights)

```bash
python train.py --version v1
```

This loads `yolov8n.pt` (pre-trained on the COCO dataset) and trains for **50 epochs**.

### Incremental Training (continue from a previous version)

```bash
python train.py --version v2 --resume_from runs/housekeeper-bee-vision/v1/weights/best.pt
```

This loads your previous `best.pt` and fine-tunes for **30 epochs**. Use this when adding new classes or expanding your dataset.

> 💡 **Tip:** When adding new classes, always include images from **previously trained classes** in the new dataset — otherwise the model may forget them. This is known as [catastrophic forgetting](https://en.wikipedia.org/wiki/Catastrophic_interference).

### Device Detection

The script automatically detects the best available device:

| Device | Condition |
|---|---|
| Apple Silicon GPU (MPS) | Mac with M1/M2/M3 chip |
| CPU | All other machines |

---

## Training Output

After training completes, the best model checkpoint is saved here:

```
runs/housekeeper-bee-vision/{version}/weights/best.pt
```

---

## Deploy the Model

Copy the trained model to the backend for inference:

```
FROM: runs/housekeeper-bee-vision/{version}/weights/best.pt
  TO: src/backend/best.pt
```

---

## Version History Reference

| Version | Started From | Notes |
|---|---|---|
| v1 | `yolo11n.pt` (COCO) | Initial training |
| v2 | `v1/weights/best.pt` | Add data / new classes |
| v3 | `v2/weights/best.pt` | Add data / new classes |

---

## Useful References

- 📖 [Ultralytics YOLOv11 Docs](https://docs.ultralytics.com/)
- 🏷️ [LabelImg GitHub](https://github.com/HumanSignal/labelImg)
- 🧠 [What is Transfer Learning?](https://en.wikipedia.org/wiki/Transfer_learning)
- ⚠️ [Catastrophic Forgetting](https://en.wikipedia.org/wiki/Catastrophic_interference)
