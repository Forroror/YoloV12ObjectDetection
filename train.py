# road dataset is trained here

from ultralytics import YOLO

if __name__ == '__main__':
    # 1. Load the YOLOv12 Small model
    model = YOLO("yolo12s.pt")

    # 2. Start training on your 4070
    model.train(
        data="autodrivedataset/data.yaml", 
        epochs=50, 
        imgsz=640, 
        device=0
    )