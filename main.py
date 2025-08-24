import cv2
import numpy as np
import time

# Load the YOLO model
print("Loading YOLO model...")
net = cv2.dnn.readNet("./weights/yolov3-tiny.weights", "./configuration/yolov3-tiny.cfg")
classes = []
with open("./configuration/coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]
print(f"Loaded {len(classes)} classes")

layer_names = net.getLayerNames()
output_layers = []
for i in net.getUnconnectedOutLayers():
    if isinstance(i, (list, tuple)):
        output_layers.append(layer_names[i[0] - 1])
    else:
        output_layers.append(layer_names[i - 1])
print(f"Output layers: {output_layers}")

colors = np.random.uniform(0, 255, size=(len(classes), 3))

# Load webcam
print("Opening webcam...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

font = cv2.FONT_HERSHEY_SIMPLEX
starting_time = time.time()
frame_id = 0

print("Starting object detection... Press ESC to exit")

while True:
    # Read webcam
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame")
        break
        
    frame_id += 1
    height, width, channels = frame.shape

    # Detecting objects
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    # Visualising data
    class_ids = []
    confidences = []
    boxes = []
    
    # Lower confidence threshold for better detection
    confidence_threshold = 0.3  # Changed from 0.1 to 0.3
    
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > confidence_threshold:
                # Object detected
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)

                # Rectangle coordinates
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)

                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Apply non-maximum suppression
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)  # Adjusted thresholds

    # Draw bounding boxes
    if len(indexes) > 0:
        for i in indexes.flatten():
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = confidences[i]
            color = colors[class_ids[i]]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), font, 0.5, color, 2)

    elapsed_time = time.time() - starting_time
    fps = frame_id / elapsed_time
    
    # Display info on frame
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), font, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Detections: {len(indexes) if len(indexes) > 0 else 0}", (10, 60), font, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, "Press ESC to exit", (10, height - 20), font, 0.5, (0, 255, 255), 2)
    
    cv2.imshow("Real-Time Object Detection", frame)
    key = cv2.waitKey(1)
    if key == 27:
        print("[button pressed] ///// [esc].")
        print("[feedback] ///// Videocapturing successfully stopped")
        break

cap.release()
cv2.destroyAllWindows()