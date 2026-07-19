from ultralytics import YOLO

if __name__ == '__main__':
        
    model = YOLO(r"D:\Rao\data\work\database\opencv\Fruits-detection\yolov8s.pt")
    result = model.train(data = r"D:\Rao\data\work\database\opencv\Fruits-detection\data.yaml",
                        epochs = 100,
                        imgsz = 640,
                        batch = 16,
                        device = 0,
                        workers = 0,
                        save = True,
                        project = r"D:\Rao\data\work\database\opencv\Fruits-detection\runs",
                        name = r"yolo8s_best1")

