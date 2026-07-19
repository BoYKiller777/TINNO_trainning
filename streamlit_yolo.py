import streamlit as st
from ultralytics import YOLO
from PIL import Image
 
st.title("水果检测")

img = st.file_uploader(      #返回类
    "请上传图片",
    type=[
        "jpg",
        "png",
        "jpeg"
    ]
)

model = YOLO(r"D:\Rao\data\work\database\opencv\Fruits-detection\runs\yolo26n_best1\weights\best.pt")

if img:
    st.image(img,"原始图像")
    image = Image.open(img)    #将类转为PIL格式输给YOLO


button = st.button("开始检测")
if button and img:
    result = model(image)
    
    st.image(result[0].plot(),     #
            "检测图像",
            channels="BGR")
    for box in result[0].boxes:
        class_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = model.names[class_id]
        st.write(f"类别：{class_name},   置信度：{conf:.2f}")
    
