from ultralytics import YOLO

# 1. Load the lightweight nano model
#model = YOLO("yolo8n.pt")
model = YOLO("./runs/detect/housekeeper-bee/v1.1/weights/best.pt")

version = 'v1.2'

# 2. Train on your small 100-image manual dataset
# We use fewer epochs because we just need a "good enough" assistant
model.train(
    data=f"./dataset_images/{version}/data.yaml", 
    epochs=50, 
    imgsz=640, 
    device='cpu',  # Use 'cpu' if you don't have a GPU
    project='housekeeper-bee',
    name=version
)