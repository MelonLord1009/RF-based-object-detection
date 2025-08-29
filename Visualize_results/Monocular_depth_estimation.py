import cv2
import torch
import timm
import numpy as np
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

# Load MiDaS model
model_type = "dpt_large"  # Options: "dpt_large", "dpt_hybrid", "midas_v2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the model from timm
model = timm.create_model(model_type, pretrained=True)
model.eval().to(device)

# Define transforms
transform = Compose([
    Resize(384, 384),  # MiDaS input resolution
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load the video
input_video = "Video_1.mp4"
output_video = "depth_video_1.mp4"

cap = cv2.VideoCapture(input_video)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Set up video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

print(f"Processing video: {input_video}")
print(f"Total frames: {frame_count}")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame for MiDaS
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    input_tensor = transform(img_rgb).unsqueeze(0).to(device)

    # Perform inference
    with torch.no_grad():
        depth_map = model(input_tensor)
    depth_map = depth_map.squeeze().cpu().numpy()

    # Normalize depth map for visualization
    depth_map_normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # Convert to color map for better visualization
    depth_colormap = cv2.applyColorMap(depth_map_normalized, cv2.COLORMAP_JET)

    # Write to output video
    out.write(depth_colormap)

    # Optional: Show the frame
    cv2.imshow("Depth Estimation", depth_colormap)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Depth video saved as {output_video}")
