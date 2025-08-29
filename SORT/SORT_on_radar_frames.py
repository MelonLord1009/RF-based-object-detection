import numpy as np
from sklearn.cluster import DBSCAN
from sort import Sort  # Ensure the SORT implementation is available
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# Load interpolated heatmaps and CFAR peaks
interpolated_heatmaps = np.load("interpolated_heatmaps.npy", allow_pickle=True)
cfar_peaks_list = np.load("cfar_peaks_list.npy", allow_pickle=True)

# Step 1: Clustering CFAR peaks using DBSCAN
def cluster_peaks(peaks, eps=2, min_samples=1):
    if len(peaks) == 0:
        return []
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(peaks)
    clusters = []
    for cluster_id in set(clustering.labels_):
        if cluster_id == -1:
            continue  # Ignore noise
        cluster = peaks[clustering.labels_ == cluster_id]
        clusters.append(cluster)
    return clusters

# Step 2: Generate bounding boxes for each cluster
def clusters_to_bounding_boxes(clusters):
    bounding_boxes = []
    for cluster in clusters:
        x_min = np.min(cluster[:, 1])  # Azimuth
        y_min = np.min(cluster[:, 0])  # Range
        x_max = np.max(cluster[:, 1])  # Azimuth
        y_max = np.max(cluster[:, 0])  # Range
        bounding_boxes.append([x_min, y_min, x_max, y_max])
    return bounding_boxes

# Step 3: Process all frames to generate bounding boxes
all_bounding_boxes = []

for peaks in cfar_peaks_list:
    clusters = cluster_peaks(peaks)
    bounding_boxes = clusters_to_bounding_boxes(clusters)
    all_bounding_boxes.append(bounding_boxes)

# Step 4: Prepare bounding boxes for SORT
prepared_bounding_boxes = []

for bounding_boxes in all_bounding_boxes:
    if len(bounding_boxes) == 0:
        prepared_bounding_boxes.append(np.empty((0, 5)))  # Empty frame
    else:
        frame_bboxes = np.array([[*bbox, 1.0] for bbox in bounding_boxes])  # Add confidence score
        prepared_bounding_boxes.append(frame_bboxes)

# Step 5: Initialize SORT and process bounding boxes
tracker = Sort()  # Initialize SORT
tracking_data = []

for frame_idx, frame_bboxes in enumerate(prepared_bounding_boxes):
    tracked_objects = tracker.update(frame_bboxes)
    # Filter out invalid values
    tracked_objects = tracked_objects[~np.isnan(tracked_objects).any(axis=1)]
    tracking_data.append(tracked_objects)

# Step 6: Save tracking data to a text file
tracking_file = "tracking_results.txt"
with open(tracking_file, "w") as f:
    for frame_idx, tracked_objects in enumerate(tracking_data):
        f.write(f"Frame {frame_idx + 1}:\n")
        for obj in tracked_objects:
            f.write(f"Object {int(obj[-1])}: {obj[:4].tolist()}\n")
        f.write("\n")
print(f"Tracking results saved to {tracking_file}")

# Step 7: Generate a video with bounding boxes and tracked objects
def update_frame(frame_idx):
    ax.clear()
    heatmap = interpolated_heatmaps[frame_idx]
    ax.imshow(heatmap, cmap="viridis", interpolation="nearest", aspect="auto")
    ax.set_title(f"Frame {frame_idx + 1}/{len(interpolated_heatmaps)}")
    ax.set_xlabel("Azimuth")
    ax.set_ylabel("Range")

    tracked_objects = tracking_data[frame_idx]
    for obj in tracked_objects:
        # Validate and draw only valid bounding boxes
        if not np.isnan(obj).any():
            x1, y1, x2, y2 = map(int, obj[:4])  # Map bounding box coordinates to integers
            obj_id = int(obj[-1])  # Get the object ID
            rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.5, edgecolor="red", facecolor="none")
            ax.add_patch(rect)
            ax.text(x1, y1 - 2, f"ID: {obj_id}", color="white", fontsize=8, backgroundcolor="red")

fig, ax = plt.subplots(figsize=(10, 8))
ani = FuncAnimation(fig, update_frame, frames=len(interpolated_heatmaps), interval=50)

# Save as MP4 video
video_file = "tracking_results.mp4"
writer = FFMpegWriter(fps=20, metadata={"title": "Object Tracking"})
ani.save(video_file, writer=writer)
plt.close(fig)
print(f"Video saved to {video_file}")
