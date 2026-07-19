from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"D:\Rao\data\work\database\opencv\Fruits-detection\runs\yolo26n_best1\weights\best.pt")
    result = model.val(data = r"D:\Rao\data\work\database\opencv\Fruits-detection\data.yaml",
            split = 'test',
            imgsz = 640,
            batch = 16,
            workers = 4)

    # 3. 打印核心指标
    print(f"平均精度均值 (mAP50-95): {result.box.map:.4f}")
    print(f"mAP@0.5 (IoU=0.5): {result.box.map50:.4f}")
    print(f"精确率 : {result.box.mp:.4f}")
    print(f"召回率 : {result.box.mr:.4f}")

    #
    results = model.predict(
        source=r"D:\Rao\data\work\database\opencv\fruits\fruits\mix\img",  # 测试图片文件夹路径
        conf=0.25,              # 置信度阈值，只显示高于此值的检测框
        iou=0.45,               # 非极大值抑制 (NMS) 的 IoU 阈值
        imgsz=640,              # 推理尺寸，应与训练时一致
        save=True,              # 保存带检测框的结果图片
        save_txt=False,         # 是否保存检测结果到 .txt 文件（YOLO 格式）
        project=r"D:\Rao\data\work\database\opencv\fruits\fruits\mix\predict",   # 结果保存的根目录
        name="yolo26n_best1",      # 本次预测的子文件夹名
        exist_ok=True,          # 允许覆盖同名文件夹
        show=False,             # 是否弹窗显示（Windows 下可能不支持）
        device=0                # 使用 GPU (0) 或 CPU (cpu)
    )

  