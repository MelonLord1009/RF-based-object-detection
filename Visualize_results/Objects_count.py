import json
import matplotlib.pyplot as plt

# Step 1: Parse the .log file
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

# Main script
file_path = 'log.log'  # Replace with your actual file path
log_data_list = parse_log_file(file_path)

# Prepare data for plotting
timestamps = []
objects = []

# Extract objects and timestamps from the log data
for log_data in log_data_list:
    data_frame = log_data.get('dataFrame', {})
    header = data_frame.get('header', {})  # Assuming 'objects' is an array
    object = header.get('objects')
    
    timestamp = log_data.get('ts')
    
    objects.append(object)
    timestamps.append(timestamp)

# Normalizing timestamps relative to the first timestamp
init_time = timestamps[0]
timestamps = [(ts - init_time) / 1000 for ts in timestamps]  # Convert to seconds

# timestamps = timestamps[:252]

# Create plot
plt.figure(figsize=(10, 6))

# Plotting objects vs timestamps
plt.plot(timestamps, objects)
# Labeling axes
plt.xlabel('Time (seconds)')
plt.ylabel('Objects')

# Set the title
plt.title('Objects vs. Relative Time')

# Display the plot
plt.show()
