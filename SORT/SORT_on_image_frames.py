import cv2
from sort import Sort
import numpy as np
import torch
import torchvision
from torchvision.transforms import functional as F

# Initialize video and tracker
video_path = 'cfar_animation_np.mp4'  # replace with the path to your video
cap = cv2.VideoCapture(video_path)
tracker = Sort()  # Initialize the SORT tracker

# For Detection part
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()  # Set to evaluation mode

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Define codec and create VideoWriter for saving output
output_path = 'ra_sort.mp4'
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Define the codec (you can use 'XVID' or 'mp4v')
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# Open a text file to save tracking information
output_txt_path = 'tracking_data.txt'
with open(output_txt_path, 'w') as f_txt:
    f_txt.write("frame,obj_id,x1,y1,x2,y2\n")  # Header for the CSV file

    def yolo_object_detection(frame, confidence_threshold=0.5):
        # Convert the frame (OpenCV BGR format) to RGB format
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Transform frame to tensor and normalize it for Faster R-CNN
        img_tensor = F.to_tensor(frame_rgb).unsqueeze(0).to(device)

        # Perform detection
        with torch.no_grad():
            outputs = model(img_tensor)

        # Parse outputs
        detections = []
        for box, score in zip(outputs[0]['boxes'], outputs[0]['scores']):
            if score >= confidence_threshold:
                # Get bounding box coordinates and confidence score
                x1, y1, x2, y2 = box.cpu().numpy()
                confidence = score.item()
                detections.append([x1, y1, x2, y2, confidence])

        return detections  # List of [x1, y1, x2, y2, confidence]

    frame_num = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Detect objects
        detections = yolo_object_detection(frame)

        # Convert detections to numpy array format for SORT
        dets = np.array(detections)

        # Track objects using SORT
        tracked_objects = tracker.update(dets)

        # Draw bounding boxes and IDs
        for obj in tracked_objects:
            x1, y1, x2, y2, obj_id = obj
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, f'ID {int(obj_id)}', (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Save tracking data to the text file
            f_txt.write(f"{frame_num},{int(obj_id)},{int(x1)},{int(y1)},{int(x2)},{int(y2)}\n")

        # Write the frame to the output file
        out.write(frame)

        # Display the frame
        cv2.imshow("Tracking", frame)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_num += 1

# Release everything when done
cap.release()
out.release()
cv2.destroyAllWindows()
