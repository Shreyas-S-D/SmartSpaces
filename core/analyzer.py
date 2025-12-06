# core/analyzer.py - Floor Plan Analysis with Computer Vision
import cv2
import numpy as np
from PIL import Image
import json
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import torchvision.transforms as transforms

class FloorPlanAnalyzer:
    """Computer Vision analyzer for floor plan images"""
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path
        # Initialize models (placeholder - integrate actual ML model)
        self.room_types = ['living_room', 'bedroom', 'kitchen', 'bathroom', 
                          'dining_room', 'hallway', 'balcony', 'garage']
        
    def process(self, image_path: str) -> Dict:
        """
        Process a floor plan image and extract architectural elements
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Get image dimensions
        height, width = image.shape[:2]
        total_area = height * width / 10000  # In square meters (approx)
        
        # Detect rooms (simulated - replace with actual ML model)
        rooms = self._detect_rooms(image)
        
        # Detect windows and doors
        windows = self._detect_windows(image)
        doors = self._detect_doors(image)
        
        # Analyze layout
        layout_analysis = self._analyze_layout(rooms, windows, doors)
        
        return {
            "image_info": {
                "dimensions": {"width": width, "height": height},
                "total_area_sqm": round(total_area, 2),
                "filename": Path(image_path).name
            },
            "rooms": rooms,
            "openings": {
                "windows": windows,
                "doors": doors
            },
            "layout_metrics": layout_analysis,
            "connectivity": self._calculate_connectivity(rooms, doors)
        }
    
    def _detect_rooms(self, image: np.ndarray) -> List[Dict]:
        """Detect rooms in floor plan (simulated detection)"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        rooms = []
        for i, contour in enumerate(contours[:8]):  # Limit to 8 rooms for demo
            if cv2.contourArea(contour) < 1000:
                continue
                
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour) / 10000  # Convert to sqm
            
            room_type = self.room_types[i % len(self.room_types)]
            
            rooms.append({
                "id": i,
                "type": room_type,
                "bounds": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
                "area_sqm": round(area, 2),
                "aspect_ratio": round(w / h, 2) if h > 0 else 1
            })
        
        return rooms
    
    def _detect_windows(self, image: np.ndarray) -> List[Dict]:
        """Detect windows in floor plan"""
        # Simplified detection - look for light-colored rectangles on walls
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        windows = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if 50 < area < 500:  # Window-sized contours
                x, y, w, h = cv2.boundingRect(contour)
                windows.append({
                    "position": {"x": x, "y": y},
                    "size": {"width": w, "height": h},
                    "area": area
                })
        
        return windows[:10]  # Limit to 10 windows
    
    def _detect_doors(self, image: np.ndarray) -> List[Dict]:
        """Detect doors in floor plan"""
        # Look for arc-shaped or rectangular openings
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Hough line transform for door frames
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=30, maxLineGap=10)
        
        doors = []
        if lines is not None:
            for line in lines[:5]:  # Limit to 5 doors
                x1, y1, x2, y2 = line[0]
                length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                if 30 < length < 120:  # Typical door width range
                    doors.append({
                        "position": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                        "length": length,
                        "type": "swing_door"
                    })
        
        return doors
    
    def _analyze_layout(self, rooms: List[Dict], windows: List[Dict], doors: List[Dict]) -> Dict:
        """Analyze layout quality metrics"""
        total_rooms = len(rooms)
        total_area = sum(room["area_sqm"] for room in rooms)
        
        # Calculate room size distribution
        room_areas = [room["area_sqm"] for room in rooms]
        
        # Window-to-wall ratio (approximate)
        window_area = sum(w["area"] for w in windows) / 10000 if windows else 0
        wall_perimeter = total_area * 4  # Approximation
        
        return {
            "total_rooms": total_rooms,
            "total_area_sqm": round(total_area, 2),
            "avg_room_size_sqm": round(np.mean(room_areas), 2) if room_areas else 0,
            "window_to_wall_ratio": round(window_area / wall_perimeter, 3) if wall_perimeter > 0 else 0,
            "room_variety": len(set(room["type"] for room in rooms)),
            "compactness_score": self._calculate_compactness(rooms)
        }
    
    def _calculate_compactness(self, rooms: List[Dict]) -> float:
        """Calculate how compact the layout is (0-100)"""
        if not rooms:
            return 0
        
        # Simplified compactness calculation
        total_area = sum(room["area_sqm"] for room in rooms)
        bounding_area = self._calculate_bounding_area(rooms)
        
        if bounding_area > 0:
            compactness = (total_area / bounding_area) * 100
            return round(min(compactness, 100), 1)
        return 0
    
    def _calculate_bounding_area(self, rooms: List[Dict]) -> float:
        """Calculate bounding area of all rooms"""
        if not rooms:
            return 0
        
        min_x = min(room["bounds"]["x"] for room in rooms)
        min_y = min(room["bounds"]["y"] for room in rooms)
        max_x = max(room["bounds"]["x"] + room["bounds"]["width"] for room in rooms)
        max_y = max(room["bounds"]["y"] + room["bounds"]["height"] for room in rooms)
        
        return (max_x - min_x) * (max_y - min_y) / 10000
    
    def _calculate_connectivity(self, rooms: List[Dict], doors: List[Dict]) -> Dict:
        """Calculate room connectivity graph"""
        # Simplified connectivity analysis
        connections = []
        room_connections = {i: 0 for i in range(len(rooms))}
        
        for door in doors[:10]:  # Analyze first 10 doors
            # Find which rooms the door connects (simplified)
            if len(rooms) >= 2:
                connections.append({
                    "from": 0,
                    "to": 1,
                    "type": "door",
                    "width": door["length"]
                })
                room_connections[0] += 1
                room_connections[1] += 1
        
        return {
            "connections": connections,
            "room_connectivity": room_connections,
            "avg_connections_per_room": np.mean(list(room_connections.values())) if room_connections else 0
        }