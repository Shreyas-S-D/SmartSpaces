# models/room_detector.py
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import json

class RoomDetector:
    """Detect rooms, doors, windows in floor plans using OpenCV/ML"""
    
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Simple CNN model for room detection (placeholder - you'll train this)
        self.model = self._build_model()
        
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        self.model.eval()
        
        # Room type labels
        self.room_labels = ['living_room', 'bedroom', 'kitchen', 'bathroom', 
                           'dining_room', 'hallway', 'balcony', 'garage', 'closet']
    
    def _build_model(self):
        """Build a simple CNN for room type classification"""
        class RoomCNN(nn.Module):
            def __init__(self, num_classes=9):
                super(RoomCNN, self).__init__()
                self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
                self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
                self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
                self.pool = nn.MaxPool2d(2, 2)
                self.fc1 = nn.Linear(128 * 28 * 28, 512)
                self.fc2 = nn.Linear(512, num_classes)
                self.dropout = nn.Dropout(0.25)
                
            def forward(self, x):
                x = self.pool(torch.relu(self.conv1(x)))
                x = self.pool(torch.relu(self.conv2(x)))
                x = self.pool(torch.relu(self.conv3(x)))
                x = x.view(-1, 128 * 28 * 28)
                x = torch.relu(self.fc1(x))
                x = self.dropout(x)
                x = self.fc2(x)
                return x
        
        return RoomCNN().to(self.device)
    
    def detect_from_image(self, image_path):
        """Detect rooms from floor plan image"""
        # Load and preprocess image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get image dimensions
        height, width = image.shape[:2]
        
        # 1. Detect rooms using contour detection (temporary until model trained)
        rooms = self._detect_rooms_contours(image)
        
        # 2. Detect windows and doors
        windows = self._detect_windows(image)
        doors = self._detect_doors(image)
        
        # 3. Classify room types (simulated for now)
        for i, room in enumerate(rooms):
            room['type'] = self.room_labels[i % len(self.room_labels)]
        
        return {
            'image_size': {'width': width, 'height': height},
            'rooms': rooms,
            'windows': windows,
            'doors': doors,
            'total_area': sum(r['area'] for r in rooms)
        }
    
    def _detect_rooms_contours(self, image):
        """Detect rooms using contour detection (temporary solution)"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply threshold
        _, thresh = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        rooms = []
        min_area = 500  # Minimum room area
        
        for i, contour in enumerate(contours):
            area = cv2.contourArea(contour)
            if area < min_area:
                continue
                
            # Get bounding box
            x, y, w, h = cv2.boundingRect(contour)
            
            # Calculate actual area in square meters (assuming scale)
            # For now, use pixels^2 / 10000 as approximation
            area_sqm = area / 10000
            
            rooms.append({
                'id': i,
                'bounds': {'x': x, 'y': y, 'width': w, 'height': h},
                'area': area,
                'area_sqm': round(area_sqm, 2),
                'center': {'x': x + w//2, 'y': y + h//2}
            })
        
        return rooms[:12]  # Limit to 12 rooms max
    
    def _detect_windows(self, image):
        """Detect windows using line detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Detect lines (windows are often shown as parallel lines)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=30, maxLineGap=10)
        
        windows = []
        if lines is not None:
            for line in lines[:20]:  # Limit to 20 windows
                x1, y1, x2, y2 = line[0]
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                
                # Window-like features: medium length, near walls
                if 20 < length < 100:
                    windows.append({
                        'start': {'x': x1, 'y': y1},
                        'end': {'x': x2, 'y': y2},
                        'length': length
                    })
        
        return windows
    
    def _detect_doors(self, image):
        """Detect doors using arc/rectangle detection"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Threshold to find door symbols (often shown as arcs)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        
        # Find contours that might be doors
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        doors = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if 100 < area < 1000:  # Door-sized contours
                # Check if it's arc-shaped (simplified)
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
                
                if circularity > 0.6:  # More circular = likely door arc
                    x, y, w, h = cv2.boundingRect(contour)
                    doors.append({
                        'position': {'x': x, 'y': y},
                        'size': {'width': w, 'height': h},
                        'type': 'swing_door'
                    })
        
        return doors[:10]  # Limit to 10 doors
    
    def save_detections(self, image_path, output_path):
        """Save detections as JSON for training"""
        detections = self.detect_from_image(image_path)
        
        with open(output_path, 'w') as f:
            json.dump(detections, f, indent=2)
        
        return detections