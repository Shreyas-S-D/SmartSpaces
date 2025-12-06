import os
import cv2
import numpy as np
import json
from collections import Counter

def analyze_dataset():
    x_path = "datasets/floor-plan-dataset/x"
    y_path = "datasets/floor-plan-dataset/y"
    
    print("🔍 Analyzing dataset structure...")
    
    x_files = os.listdir(x_path)
    y_files = os.listdir(y_path)
    
    print(f"X files: {len(x_files)}, Y files: {len(y_files)}")
    print("First 10 X files:", x_files[:10])
    print("First 10 Y files:", y_files[:10])
    
    # Check file matching
    matched_pairs = []
    for x_file in x_files[:10]:  # Check first 10
        # Try to find matching y file
        base_name = os.path.splitext(x_file)[0]
        possible_y_files = [f for f in y_files if base_name in f]
        if possible_y_files:
            matched_pairs.append((x_file, possible_y_files[0]))
    
    print(f"Found {len(matched_pairs)} matched pairs")
    
    # Analyze room distribution in first few samples
    room_counts = []
    for x_file, y_file in matched_pairs[:5]:
        try:
            mask = cv2.imread(os.path.join(y_path, y_file))
            if mask is not None:
                # Count unique colors (rooms)
                unique_colors = np.unique(mask.reshape(-1, mask.shape[2]), axis=0)
                room_counts.append(len(unique_colors))
                print(f"{y_file}: {len(unique_colors)} room types, shape: {mask.shape}")
        except Exception as e:
            print(f"Error analyzing {y_file}: {e}")
    
    return matched_pairs

if __name__ == "__main__":
    analyze_dataset()