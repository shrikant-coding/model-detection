# Component Detection with YOLO

This project uses YOLO (You Only Look Once) for detecting electronic components in images, such as resistors, capacitors, ICs, and sensors.

## Features

- Detect components in uploaded images
- Command-line prediction script
- Streamlit web app for easy demo
- Pre-trained YOLO model weights

## Setup

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Download YOLOv8 weights and place in `weights/` folder.

3. Place sample images in `dataset/` folder.

## Usage

### Command Line
```
python run_predict.py --source path/to/image.jpg
```

### Web App
```
streamlit run app.py
```

## Project Structure

- `dataset/` - Sample images of components
- `weights/` - Pre-trained YOLO model weights
- `detect_components.py` - Core detection module
- `run_predict.py` - Command-line prediction script
- `app.py` - Streamlit web application
- `requirements.txt` - Python dependencies
- `README.md` - This file