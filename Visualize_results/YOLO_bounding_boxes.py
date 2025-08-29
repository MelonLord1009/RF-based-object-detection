import cv2
import torch

# Load pre-trained YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

# Path to input video (dashcam footage)
video_path = 'Video_2.mp4'

# Open the video file
cap = cv2.VideoCapture(video_path)

# Get video frame dimensions and framerate
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Output video writer
output_path = 'bb_2.mp4'
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# Process video frames
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Use YOLO model to detect objects in the frame
    results = model(frame)

    # Get detections (bounding boxes, labels, confidence scores)
    detections = results.xyxy[0].cpu().numpy()  # (x1, y1, x2, y2, conf, class)

    for *bbox, conf, cls in detections:
        # Draw bounding boxes and labels
        x1, y1, x2, y2 = map(int, bbox)
        label = f'{model.names[int(cls)]} {conf:.2f}'
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Write the labeled frame to the output video
    out.write(frame)

    # Optionally display the frame (press 'q' to stop)
    cv2.imshow('YOLO Object Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()
