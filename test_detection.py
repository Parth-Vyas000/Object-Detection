import cv2
import numpy as np
import os

print("=== YOLO Object Detection Test ===")

# Check if files exist
print("Checking required files...")
weights_path = "./weights/yolov3-tiny.weights"
config_path = "./configuration/yolov3-tiny.cfg"
names_path = "./configuration/coco.names"

print(f"Weights file exists: {os.path.exists(weights_path)}")
print(f"Config file exists: {os.path.exists(config_path)}")
print(f"Names file exists: {os.path.exists(names_path)}")

# Load the YOLO model
print("\nLoading YOLO model...")
try:
    net = cv2.dnn.readNet(weights_path, config_path)
    print("✓ YOLO model loaded successfully")
except Exception as e:
    print(f"✗ Error loading YOLO model: {e}")
    exit()

# Load classes
try:
    with open(names_path, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    print(f"✓ Loaded {len(classes)} classes")
    print(f"First 5 classes: {classes[:5]}")
except Exception as e:
    print(f"✗ Error loading classes: {e}")
    exit()

# Get output layers
layer_names = net.getLayerNames()
output_layers = []
for i in net.getUnconnectedOutLayers():
    if isinstance(i, (list, tuple)):
        output_layers.append(layer_names[i[0] - 1])
    else:
        output_layers.append(layer_names[i - 1])
print(f"✓ Output layers: {output_layers}")

# Test webcam
print("\nTesting webcam...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("✗ Could not open webcam")
    exit()
else:
    print("✓ Webcam opened successfully")

# Read one frame for testing
ret, frame = cap.read()
if ret:
    print(f"✓ Frame captured: {frame.shape}")
    
    # Test object detection on this frame
    height, width, channels = frame.shape
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    
    print(f"✓ YOLO forward pass completed")
    print(f"Number of output layers: {len(outs)}")
    
    # Check detections
    detections = 0
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.3:  # Lower threshold for testing
                detections += 1
                print(f"Detection: {classes[class_id]} with confidence {confidence:.3f}")
    
    if detections == 0:
        print("⚠ No objects detected with confidence > 0.3")
        print("Trying with lower threshold...")
        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > 0.1:  # Very low threshold
                    print(f"Detection: {classes[class_id]} with confidence {confidence:.3f}")
    
else:
    print("✗ Could not read frame")

cap.release()
print("\n=== Test completed ===") 