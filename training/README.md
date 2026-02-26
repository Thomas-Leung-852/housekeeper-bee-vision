# Housekeeper Bee Vision — Training Guide

Welcome! This repository provides everything you need to prepare training data and train the Housekeeper Bee Vision model. Depending on your experience level, start from the folder that suits you best.

---

## 📁 Folder Structure

```
📁 beginner/
   ├── 📁 datasets/
   ├── 📁 scripts/
   └── README.md

📁 advance user/
   ├── 📁 method 1/
   ├── 📁 method 2/
   └── README.md
```

---

## 🟢 Beginner

**Start here if you are new to YOLO or object detection.**

The `beginner/` folder walks you through the overall training process end to end. The `datasets/` folder contains sample data to get you started, and the `scripts/` folder contains the training scripts. The README covers each stage of the pipeline — setting up your environment, labelling images, organising your dataset, running training, and deploying the model — explained in plain language with commands you can run directly.

👉 Go to [`beginner/README.md`](./beginner/README.md)

---

## 🔵 Advance User

**Start here if you are already familiar with the training process and want to focus on dataset preparation.**

The `advance user/` folder focuses on two different methods for building and growing a high-quality training dataset. Each method has its own folder with scripts and instructions.

### Method 1 — Data Augmentation (`/method 1`)
Expand a small set of manually labelled images into a larger dataset automatically using `data-augmentation-yolo.py`. The script generates multiple variations per image (flip, brightness, contrast, blur, noise, rotation) and preserves the bounding box labels for each variation. Use this when you have limited source images and want to scale up the dataset quickly without additional recording.

### Method 2 — Incremental Class Expansion (`/method 2`)
Grow the model over time by recording new video footage, extracting frames, and training on top of the previous best checkpoint. Always include images from previously trained classes in each new dataset to prevent the model from forgetting them. Use this when you are ready to add new classes to an already-trained model.

👉 Go to [`advance user/README.md`](./advance%20user/README.md)

---

> 💡 **Not sure where to start?** Go with `beginner/` first to understand the full picture, then come back to `advance user/` when you are ready to scale up your dataset or expand the model.
