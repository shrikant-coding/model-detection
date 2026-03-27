import cv2
import gradio as gr
from ultralytics import YOLO
from PIL import Image

# Load your trained model
model = YOLO("D:/model detection/runs/detect/train2/weights/best.pt")

# Function for image upload
def detect_image(image):
    results = model.predict(source=image, imgsz=640)
    return results[0].plot()

# Function for video upload
def detect_video(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    results = model.predict(source=frame, imgsz=640)
    return results[0].plot()

# Function for webcam snapshot
def detect_webcam():
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    results = model.predict(source=frame, imgsz=640)
    return results[0].plot()

with gr.Blocks() as demo:
    gr.Markdown("# YOLOv8 Object Detection")
    gr.Markdown("Upload an image, upload a video, or capture from webcam.")

    with gr.Tab("Image Upload"):
        img_input = gr.Image(type="filepath", label="Upload Image")
        img_output = gr.Image(type="numpy", label="Detections")
        img_button = gr.Button("Run Detection")
        img_button.click(fn=detect_image, inputs=img_input, outputs=img_output)

    with gr.Tab("Video Upload"):
        vid_input = gr.Video(label="Upload Video")
        vid_output = gr.Image(type="numpy", label="First Frame Detection")
        vid_button = gr.Button("Run Detection")
        vid_button.click(fn=detect_video, inputs=vid_input, outputs=vid_output)

    with gr.Tab("Webcam Snapshot"):
        cam_output = gr.Image(type="numpy", label="Detections")
        cam_button = gr.Button("Capture from Webcam")
        cam_button.click(fn=detect_webcam, inputs=[], outputs=cam_output)

demo.launch()
