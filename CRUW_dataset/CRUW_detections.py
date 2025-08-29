import numpy as np
import matplotlib.pyplot as plt
import os
import glob
from sklearn.cluster import DBSCAN

# Path to the directory containing .npy files
data_directory = "RADAR_RA_H/"
file_pattern = os.path.join(data_directory, "*0000.npy")

# Get all .npy files and sort them to ensure correct order
npy_files = sorted(glob.glob(file_pattern))

# CFAR Parameters
guard_cells = 2
training_cells = 4
threshold_multiplier = 2.5

# DBSCAN Clustering Parameters
eps = 3  # Maximum distance for clustering
min_samples = 1  # Minimum number of points to form a cluster

# CFAR Function
def cfar_2d(heatmap, guard_cells, training_cells, threshold_multiplier):
    rows, cols = heatmap.shape
    detection_map = np.zeros_like(heatmap)
    for i in range(training_cells + guard_cells, rows - training_cells - guard_cells):
        for j in range(training_cells + guard_cells, cols - training_cells - guard_cells):
            # Extract the cell under test and its surrounding cells
            cell_window = heatmap[
                i - training_cells - guard_cells : i + training_cells + guard_cells + 1,
                j - training_cells - guard_cells : j + training_cells + guard_cells + 1
            ]
            # Exclude guard cells and the cell under test
            training_area = np.delete(
                cell_window.flatten(),
                [(training_cells + guard_cells) * (2 * guard_cells + 1) + guard_cells]
            )
            # Calculate noise level and threshold
            noise_level = np.mean(training_area)
            threshold = noise_level * threshold_multiplier
            if heatmap[i, j] > threshold:
                detection_map[i, j] = 1
    return detection_map

# Function to cluster nearby peaks using DBSCAN
def cluster_peaks(peaks):
    if len(peaks) == 0:
        return peaks
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(peaks)
    unique_labels = np.unique(clustering.labels_)
    clustered_peaks = []
    for label in unique_labels:
        if label == -1:  # Noise points
            continue
        cluster_points = peaks[clustering.labels_ == label]
        clustered_peaks.append(cluster_points.mean(axis=0))  # Compute cluster center
    return np.array(clustered_peaks)

# Load the first frame of radar data
if len(npy_files) == 0:
    raise ValueError("No .npy files found in the specified directory.")

file_path = npy_files[0]  # Process only the first file
radar_data = np.load(file_path)
radar_magnitude = np.sqrt(radar_data[..., 0]**2 + radar_data[..., 1]**2)

# Apply CFAR to find peaks
detection_map = cfar_2d(radar_magnitude, guard_cells, training_cells, threshold_multiplier)
peaks = np.column_stack(np.where(detection_map == 1))  # Extract peak coordinates

# Cluster peaks
clustered_peaks = cluster_peaks(peaks)
# clustered_peaks = peaks

# Plot the heatmap and peaks
fig, ax = plt.subplots(figsize=(10, 8))
heatmap = ax.imshow(radar_magnitude, aspect='auto', cmap='viridis', origin='lower', extent=[-90, 90, 0, 25])
ax.set_title("Radar Range-Azimuth Heatmap with Detected Peaks")
ax.set_xlabel("Azimuth (degrees)")
ax.set_ylabel("Range (m)")
fig.colorbar(heatmap, ax=ax, label="Magnitude")

# Plot clustered peaks
if len(clustered_peaks) > 0:
    peak_ranges = clustered_peaks[:, 0] * (25 / radar_magnitude.shape[0])  # Scale rows to meters
    peak_angles = clustered_peaks[:, 1] * (180 / radar_magnitude.shape[1]) - 90  # Scale cols to degrees
    ax.scatter(peak_angles, peak_ranges, color='white', s=15, label="Clustered Peaks")
    ax.legend()

plt.show()
