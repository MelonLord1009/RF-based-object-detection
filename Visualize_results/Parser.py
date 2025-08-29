import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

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

# Function to update the heatmap for each timestamp
def update_heatmap(i, valid_azimuth_static_values, img):
    zi = process(valid_azimuth_static_values[i])
    img.set_array(zi)
    return img,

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

# Normalizing timestamps
if timestamps:
    init_time = timestamps[0]
    for i in range(0,len(timestamps)):
        timestamps[i] = timestamps[i] - init_time
        timestamps[i]/=1000

# Plotting setup
fig, ax = plt.subplots()
zi = process(valid_azimuth_static_values[0])

# Inverting x and y axes in the heatmap without changing labels
img = ax.imshow(zi, interpolation='nearest', cmap='viridis',
                extent=[-90, 90, 0, range_depth], aspect='auto')  # Note the order of extent

# Adding a color bar
cbar = plt.colorbar(img)
cbar.set_label('Magnitude')

# Function to display timestamp on plot
def display_timestamp(i):
    ax.set_title(f'Time: {timestamps[i]}')

# Combine update_heatmap and display_timestamp
def update(i):
    update_heatmap(i, valid_azimuth_static_values, img)
    display_timestamp(i)

# Create animation
ani = FuncAnimation(fig, update, frames=len(valid_azimuth_static_values), interval=250)

# Save animation as MP4
# ani.save('RAMap_1.mp4', writer='ffmpeg', fps=4)

plt.show()
