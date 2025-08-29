import json
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Parsing the .log file
def parse_log_file(file_path):
    log_data_list = []
    
    try:
        with open(file_path, 'r') as file:
            for line in file:
                line = line.strip()
                if line:
                    line = line.replace("'", '"')  # Replace single quotes with double quotes for JSON compatibility
                    try:
                        log_data = json.loads(line)
                        log_data_list.append(log_data)
                    except json.JSONDecodeError as e:
                        print(f"Error decoding JSON: {e} for line: {line}")
    
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return []

    return log_data_list

# Parameters for processing
tx_azimuth_antennas = 2
rx_antennas = 4
range_bins = 256 
angle_bins = 64
range_res = 11.6/range_bins
range_bias = 0.07

t = np.arange(-angle_bins//2 + 1, angle_bins//2) * (2 / angle_bins)
t = np.arcsin(t)
r = np.arange(range_bins) * range_res

range_depth = range_bins * range_res
range_width, grid_res = range_depth / 2, 400

ri = np.linspace(0, range_depth, grid_res)
ti = np.linspace(-np.pi/2, np.pi/2, angle_bins)
ri, ti = np.meshgrid(ri, ti)

# Processing function
def process(data):
    a = data

    # Combine real and imaginary parts into complex numbers
    a = np.array([a[i] + 1j * a[i+1] for i in range(0, len(a), 2)])
    a = np.reshape(a, (range_bins, tx_azimuth_antennas * rx_antennas))

    # Apply FFT on the azimuth dimension (angle bins)
    a = np.fft.fft(a, angle_bins)

    # Take the absolute value
    a = np.abs(a)
    a = np.fft.fftshift(a, axes=(1,))  # Shift zero frequency component to center

    # Cut off the first angle bin
    a = a[:, 1:]

    zi = a[:-1, :-1][::-1, ::-1]

    return zi

# Main script
file_path = 'log.log'  # Replace with your actual file path
log_data_list = parse_log_file(file_path)

# Prepare data for heatmap
valid_azimuth_static_values = []
timestamps = []

# Extract azimuth_static values and timestamps from the log data
for log_data in log_data_list:
    data_frame = log_data.get('dataFrame', {})
    azimuth_static = data_frame.get('azimuth_static')
    timestamp = log_data.get('ts')

    if azimuth_static is not None and len(azimuth_static) == 4096:
        valid_azimuth_static_values.append(azimuth_static)
        timestamps.append(timestamp)

def cfar_2d(heatmap, guard_cells, training_cells, threshold_multiplier):
    rows, cols = heatmap.shape
    detection_map = np.zeros_like(heatmap)

    for i in range(training_cells + guard_cells, rows - training_cells - guard_cells):
        for j in range(training_cells + guard_cells, cols - training_cells - guard_cells):
            # Define the guard and training cell area
            cell_window = heatmap[
                i - training_cells - guard_cells : i + training_cells + guard_cells + 1,
                j - training_cells - guard_cells : j + training_cells + guard_cells + 1
            ]
            
            # Exclude guard cells and the cell under test
            training_area = np.delete(cell_window.flatten(), 
                                      [(training_cells + guard_cells) * (2 * guard_cells + 1) + guard_cells])
            
            # Estimate noise from the training cells
            noise_level = np.mean(training_area)
            threshold = noise_level * threshold_multiplier
            
            # Compare cell under test with threshold
            if heatmap[i, j] > threshold:
                detection_map[i, j] = 1  # Peak detected

    return detection_map

# CFAR parameters
guard_cells = 1
training_cells = 4
# set between 2 and 3 for good results
threshold_multiplier = 2.5

# Pick a random heatmap
test = 1
heatmap = process(valid_azimuth_static_values[test])

# Run CFAR to detect peaks
detection_map = cfar_2d(heatmap, guard_cells, training_cells, threshold_multiplier)

# Plot the heatmap with detected peaks
#, extent=[-90, 90, 0, range_depth], aspect='auto'
plt.figure(figsize=(10, 8))
plt.imshow(heatmap, cmap='viridis', interpolation='nearest', extent=[-90, 90, 0, 11.6], aspect='auto')
plt.colorbar(label='Intensity')

# Calculate actual positions for detected peaks
peak_ranges, peak_angles = np.where(detection_map == 1)
peak_ranges = peak_ranges * (11.6 / range_bins)  # Scale to meters
peak_angles = peak_angles * (180 / angle_bins) - 90  # Scale to degrees
plt.scatter(peak_angles, peak_ranges, color='white', marker='.',s = 0.1, label='Detected Peaks')

plt.title('Range-Azimuth Heatmap with CFAR Peak Detection')
plt.xlabel('Azimuth')
plt.ylabel('Range')
plt.show()

# print(peak_indices[1].shape)

# print(heatmap.shape)