# WS_Object_detection_using_web_camera

## NAME:VEDHANTH H
## REG NO:212224240181

## AIM:
To perform real-time object detection using a trained YOLO v4 model through your laptop camera.

## Algorithm:
Initialize the webcam using OpenCV. Load the YOLOv4 pre-trained model (yolov4.weights) and configuration (yolov4.cfg). Load the COCO class labels (coco.names) and assign random colors for visualization. Capture frames continuously from the webcam. Preprocess each frame by creating a blob and pass it through the YOLOv4 network. Extract detected object bounding boxes, class IDs, and confidences. Apply Non-Maximum Suppression (NMS) to remove overlapping boxes. Draw bounding boxes and labels for detected objects on the frame. Display the frames inline in Jupyter Notebook using matplotlib. Stop detection by pressing the “Stop Detection” button in the notebook


## PROGRAM:
```
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Read image
image = cv2.imread("imgg-01.jpg")

# Perform object detection
results = model(image)

# Print detected objects
for box in results[0].boxes:
    cls = int(box.cls)
    conf = float(box.conf)
    print(f"{model.names[cls]} : {conf:.2f}")

# Draw detections on image
output = results[0].plot()

# Convert BGR to RGB
output = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

# Display image
plt.figure(figsize=(12, 8))
plt.imshow(output)
plt.axis('off')
plt.show()

```

## OUTPUT:
#### ORIGINAL IMAGE:

<img width="612" height="408" alt="imgg-01" src="https://github.com/user-attachments/assets/fb715dab-1ce8-4feb-acda-a4b5b2d95512" />


#### OBJECT DETECTED IMAGE:

<img width="1151" height="768" alt="image" src="https://github.com/user-attachments/assets/01007665-9e5e-4adf-8899-d6a2a51ee02b" />


## RESULT:
The webcam captures live video frames. YOLOv4 detects objects like person, chair, laptop, bottle, etc. in real-time. Detected objects are highlighted with bounding boxes and class labels. Frames are displayed inline in the Jupyter Notebook. Detection stops when the “Stop Detection” button is pressed.
