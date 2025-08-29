# UGRC - I

This repository contains Python scripts for a robust multi-object detection and tracking system using millimeter-wave radar data and video frames. The project integrates various components, including Constant False Alarm Rate (CFAR) detection, object tracking using SORT, interpolation techniques, and YOLO for object detection on video frames.

## Features
- Parse radar log files for Range-Azimuth (RA) data.
- Generate RA heatmaps using FFT processing.
- Use interpolation to enhance the frame rate of radar data.
- Apply CFAR detection to identify objects in RA data.
- Visualize the detected objects.
- Track objects across radar frames using the SORT algorithm.
- Detect objects in video frames using YOLO.
- Track objects across video frames using the SORT algorithm.

## Setup

### Installation
1. Install the required Python packages:
    ```bash
    pip install -r requirements.txt
    ```

### Data Requirements
- A radar log file (`log.log`) containing raw radar static data.
- A video file (e.g., `Video_1.mp4`) corresponding to the radar data.
- The files used are available in this gdrive link - https://drive.google.com/drive/folders/16gUS1V0pz3AHgLbZLv_afRM5o3Dtjwom?usp=sharing
- (Optional) Donwload the CRUW dataset as an alternative, available on the gdrive link - https://drive.google.com/drive/folders/1ehwT1ijCIJ8ykgckod3SeXMmRCzrd9HG?usp=sharing

## Files Description

### Main Visualization Scripts
1. **Parser.py**: Parses radar log files and processes RA data to generate heatmaps and animations.  
   Example: `python Parser.py`
   
2. **CFAR.py**: Applies CFAR detection to RA heatmaps to identify peaks (potential objects).  
   Example: `python CFAR.py`

3. **Interpolate.py**: Interpolates radar data to enhance the frame rate for smoother tracking.  
   Example: `python Interpolate.py`

4. **Objects_count.py**: Counts the number of detected objects based on CFAR peaks.  
   Example: `python Objects_count.py`

5. **YOLO_bounding_boxes.py**: Detects objects in a video using YOLO and draws bounding boxes.  
   Example: `python YOLO_bounding_boxes.py`

6. **SORT_on_image_frames.py**: Tracks detected objects across frames using SORT.  
   Example: `python SORT_on_image_frames.py`

### SORT scripts
1. **SORT_on_image_frames.py**: Applies SORT Algorithm on a video and generates a demo video and a text file with the object tags.
   Example: `python SORT_on_image_frames.py`

2. **SORT_on_radar_frames.py**: Applies SORT Algorithm on given RA frames and CFAR peak detections and generates a demo video and a text file with the object tags.
   Example: `python SORT_on_radar_frames.py`

### CRUW dataset
1. **CRUW_detections.py**: Code for parsing and visualizing data in the CRUW dataset.
   Example: `python CRUW_detections.py`

## Usage

### Step-by-Step Workflow
1. **For Visualzing Results**:
    - Make sure to have a log file (Ex: log.log) and a corresponding video file (Ex: video1.mp4).
    - Appropriately name the output files. 

2. **For Using SORT**:
    - Make sure to clone the SORT github Repository in the same directory (SORT) as the code. Ensure that 'sort.py' is present in this directory before executing.
    - Make sure to have a log file (Ex: log.log) and a corresponding video file (Ex: video1.mp4).
    - Appropriately name the output files. 

3. **For using CRUW dataset**:
    - Download the CRUW dataset available in this gdrive link given.
    - Choose any dataset among the ones available here and copy the directory named "RADAR_RA_H" into the present directory.
    - You can now compare the results with the appropriately named corresponding images available in the "IMAGES_0" directory.

## Requirements
- Python 3.8+
- Required libraries (install via `requirements.txt`):
    - numpy
    - matplotlib
    - opencv-python
    - torch
    - torchvision
    - scikit-learn
    - ultralytics (for YOLOv5)

## Results
Some of the results that we have obtained in the duration of this UGRC have been documented in the given gdrive link - https://drive.google.com/file/d/1tfE9kXNlL8ljhp-PBvD8y-c9Wi_FuDvj/view?usp=sharing

## Acknowledgments
This project was guided by Prof. Ayon Chakraborty, whose expertise and mentorship provided direction throughout the development process. Access to radar equipment and technical resources was instrumental in completing this project.

---

Explore the individual files and scripts for more details on implementation.