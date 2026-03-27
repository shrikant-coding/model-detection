import cv2
import numpy as np
from ultralytics import YOLO
import os

class ComponentDetector:
    def __init__(self, model_path='weights/yolov8n.pt'):
        """
        Initialize the YOLO model for component detection.
        
        Args:
            model_path (str): Path to the YOLO model weights
        """
        self.model = YOLO(model_path)
        
    def detect(self, image_path):
        """
        Run detection on an image.
        
        Args:
            image_path (str): Path to the input image
            
        Returns:
            dict: Detection results with bounding boxes and labels
        """
        # Run inference
        results = self.model(image_path)
        
        # Extract results
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = box.conf[0].cpu().numpy()
                class_id = int(box.cls[0].cpu().numpy())
                class_name = result.names[class_id]
                
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(confidence),
                    'label': class_name
                })
        
        return {
            'image_path': image_path,
            'detections': detections
        }
    
    def detect_from_array(self, image_array):
        """
        Run detection on an image array (for webcam/streamlit).
        
        Args:
            image_array (np.ndarray): Input image as numpy array
            
        Returns:
            dict: Detection results
        """
        # Run inference
        results = self.model(image_array)
        
        # Extract results
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = box.conf[0].cpu().numpy()
                class_id = int(box.cls[0].cpu().numpy())
                class_name = result.names[class_id]
                
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': float(confidence),
                    'label': class_name
                })
        
        return detections
    
    def draw_detections(self, image_path, detections):
        """
        Draw bounding boxes on the image.
        
        Args:
            image_path (str): Path to the input image
            detections (list): List of detection dictionaries
            
        Returns:
            np.ndarray: Image with drawn detections
        """
        image = cv2.imread(image_path)
        
        for detection in detections:
            bbox = detection['bbox']
            label = detection['label']
            confidence = detection['confidence']
            
            # Draw rectangle
            cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # Draw label
            text = f"{label}: {confidence:.2f}"
            cv2.putText(image, text, (bbox[0], bbox[1] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return image