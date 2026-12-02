#Practical 5- Object Detection 5
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
results = model(r"https://mixingimages.in/wp-content/uploads/2023/09/Birds-Wallpaper.jpg")
results[0].show()
