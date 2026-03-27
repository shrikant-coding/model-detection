#!/usr/bin/env python3
"""
Command-line script for running component detection on images.
"""

import argparse
import cv2
import os
from detect_components import ComponentDetector

def main():
    parser = argparse.ArgumentParser(description='Detect electronic components in images')
    parser.add_argument('--source', required=True, help='Path to input image')
    parser.add_argument('--model', default='weights/yolov8n.pt', help='Path to YOLO model weights')
    parser.add_argument('--output', help='Path to save output image (optional)')
    parser.add_argument('--show', action='store_true', help='Display result image')
    
    args = parser.parse_args()
    
    # Check if input file exists
    if not os.path.exists(args.source):
        print(f"Error: Input file '{args.source}' not found.")
        return
    
    # Initialize detector
    detector = ComponentDetector(args.model)
    
    # Run detection
    print(f"Running detection on {args.source}...")
    result = detector.detect(args.source)
    
    # Print results
    print(f"Found {len(result['detections'])} components:")
    for i, detection in enumerate(result['detections'], 1):
        bbox = detection['bbox']
        label = detection['label']
        confidence = detection['confidence']
        print(f"{i}. {label} (confidence: {confidence:.2f}) at [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")
    
    # Draw and save/show results if requested
    if args.output or args.show:
        image_with_detections = detector.draw_detections(args.source, result['detections'])
        
        if args.output:
            cv2.imwrite(args.output, image_with_detections)
            print(f"Result saved to {args.output}")
        
        if args.show:
            cv2.imshow('Detections', image_with_detections)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

if __name__ == '__main__':
    main()