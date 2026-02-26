# Preparing Training Data

Two methods are available depending on your situation. Both output a dataset ready for `train.py`.

**Method 1 — Data Augmentation** (`/method 1`)
Start with a small set of manually labelled images and multiply them using `data-augmentation-yolo.py`. The script automatically generates variations (flip, brightness, contrast, blur, noise, rotation) and preserves the bounding box labels for each variation. Use this method when you have limited source images and want to expand the dataset quickly without additional recording.

**Method 2 — Incremental Class Expansion** (`/method 2`)
Record new video footage for each new class, extract frames using `exctra-frames.py`, and label them with LabelImg. Always include images from previously trained classes in the new dataset to prevent the model from forgetting them. Use this method when you are adding new classes to an already-trained model.
