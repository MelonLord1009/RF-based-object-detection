import json
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from matplotlib.animation import FuncAnimation

# Step 1: Parsing the .log file
def parse_log_file(file_path):
    log_data_list = []
    try:
        with open(file_path, 'r') as file:
            for line in file:
                line = line.strip()
                if line:
                    line = line.replace("'", '"')  
                    try:
                        log_data = json.loads(line)
                        log_data_list.append(log_data)
                    except json.JSONDecodeError as e:
                        print(f"Error decoding JSON: {e} for line: {line}")
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return []
    return log_data_list

# Step 2: Radar parameters
tx_azimuth_antennas = 2
rx_antennas = 4
range_bins = 256
angle_bins = 64
range_res = 11.6 / range_bins

# Step 3: Processing function
def process(data):
    a = data
    a = np.array([a[i] + 1j * a[i + 1] for i in range(0, len(a), 2)])
    a = np.reshape(a, (range_bins, tx_azimuth_antennas * rx_antennas))
    a = np.fft.fft(a, angle_bins)
    a = np.abs(a)
    a = np.fft.fftshift(a, axes=(1,))
    a = a[:, 1:]  # Cut off the first angle bin
    return a

# Step 4: Data extraction
file_path = 'log.log'  # Replace with your actual file path
log_data_list = parse_log_file(file_path)

valid_azimuth_static_values = []
timestamps = []

for log_data in log_data_list:
    data_frame = log_data.get('dataFrame', {})
    azimuth_static = data_frame.get('azimuth_static')
    timestamp = log_data.get('ts')
    if azimuth_static is not None and len(azimuth_static) == 4096:
        valid_azimuth_static_values.append(azimuth_static)
        timestamps.append(timestamp)

# Use only the first few frames
num_frames = 10
valid_azimuth_static_values = valid_azimuth_static_values[:num_frames]
timestamps = timestamps[:num_frames]

# Step 5: Interpolation functions
def interpolate_frames(heatmaps, timestamps, num_intermediate_frames=3):
    interpolated_heatmaps = []
    interpolated_timestamps = []
    for i in range(len(heatmaps) - 1):
        interpolated_heatmaps.append(heatmaps[i])
        interpolated_timestamps.append(timestamps[i])
        for j in range(1, num_intermediate_frames + 1):
            alpha = j / (num_intermediate_frames + 1)
            interpolated_heatmap = (1 - alpha) * heatmaps[i] + alpha * heatmaps[i + 1]
            interpolated_timestamp = (1 - alpha) * timestamps[i] + alpha * timestamps[i + 1]
            interpolated_heatmaps.append(interpolated_heatmap)
            interpolated_timestamps.append(interpolated_timestamp)
    interpolated_heatmaps.append(heatmaps[-1])
    interpolated_timestamps.append(timestamps[-1])
    return interpolated_heatmaps, interpolated_timestamps

# Step 6: Processing heatmaps
processed_heatmaps = [process(data) for data in valid_azimuth_static_values]
num_intermediate_frames = 3
interpolated_heatmaps, interpolated_timestamps = interpolate_frames(processed_heatmaps, timestamps, num_intermediate_frames)

# Step 7: Create animation to visualize
def update_frame(frame_idx):
    heatmap = interpolated_heatmaps[frame_idx]
    ax.clear()
    ax.imshow(heatmap, cmap='viridis', interpolation='nearest', aspect='auto')
    ax.set_title(f'Frame {frame_idx + 1}/{len(interpolated_heatmaps)}')
    ax.set_xlabel('Azimuth')
    ax.set_ylabel('Range')

fig, ax = plt.subplots(figsize=(10, 8))
ani = FuncAnimation(fig, update_frame, frames=len(interpolated_heatmaps), interval=200)
plt.show()
