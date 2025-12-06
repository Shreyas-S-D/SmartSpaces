import torch
import torch.nn as nn
import numpy as np
import cv2
import os
import json
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from scipy import ndimage
import math
import random

# Import dataset processor
# This block attempts to import but the RealDatasetLoader class is defined below
try:
    from dataset_processor import FloorPlanDatasetProcessor
except ImportError:
    print("⚠️ dataset_processor not available, using file fallback methods")
    # Define a dummy variable to avoid later NameError if needed
    FloorPlanDatasetProcessor = None
    

# Room standards (in feet)
ROOM_STANDARDS = {
    'bedroom': {'min_area': 120, 'preferred_area': 200, 'min_width': 10, 'min_length': 12},
    'bathroom': {'min_area': 35, 'preferred_area': 50, 'min_width': 5, 'min_length': 7},
    'living_room': {'min_area': 200, 'preferred_area': 300, 'min_width': 12, 'min_length': 15},
    'kitchen': {'min_area': 100, 'preferred_area': 150, 'min_width': 8, 'min_length': 10},
    'hallway': {'min_width': 3, 'preferred_width': 4}
}

def calculate_room_stats(grid, total_area_sqft=0):
    """Calculate statistics with real dimensions"""
    stats = {
        'bedroom': 0,
        'bathroom': 0, 
        'living_area': 0,
        'kitchen': 0,
        'walls': int(np.sum(grid == 1)),
        'open_space': int(np.sum(grid == 0)),
        'windows': int(np.sum(grid == 6)),
        'room_areas': {},
        'total_utilizable_area': 0
    }
    
    # Count rooms and calculate areas using connected components
    for room_type, room_name in [(2, 'bedroom'), (3, 'living_area'), (4, 'bathroom'), (5, 'kitchen')]:
        room_mask = grid == room_type
        if np.any(room_mask):
            labeled, num_features = ndimage.label(room_mask)
            stats[room_name] = num_features
            
            # Calculate area for each room
            for i in range(1, num_features + 1):
                room_area = np.sum(labeled == i)
                stats['room_areas'][f'{room_name}_{i}'] = int(room_area)
    
    # Calculate utilization
    total_cells = grid.size
    used_space = total_cells - stats['open_space']
    stats['utilization_rate'] = float(round(used_space / total_cells * 100, 1))
    
    # If total area is provided, convert to square feet
    if total_area_sqft > 0 and total_cells > 0:
        cell_area = total_area_sqft / total_cells
        stats['total_utilizable_area'] = round(used_space * cell_area, 1)
        
        # Convert room areas to square feet
        for room_key, cell_area_val in stats['room_areas'].items():
            stats['room_areas'][room_key] = round(cell_area_val * cell_area, 1)
    
    return stats

def calculate_sustainability_score(grid, requirements, total_area_sqft):
    """Calculates the Sustainability Score (0-100) based on multiple metrics."""
    # Weights for the scoring system (can be tuned)
    W_LIGHT = 40
    W_VENT = 30
    W_EFFICIENCY = 30
    
    height, width = grid.shape
    
    # --- 1. Natural Lighting Score (Max W_LIGHT) ---
    window_mask = (grid == 6)
    interior_space_mask = (grid != 1) & (grid != 6) # All non-wall, non-window areas
    
    if np.any(window_mask) and np.sum(interior_space_mask) > 0:
        # Distance to nearest window: cells closest to windows score highest
        distance_to_window = ndimage.distance_transform_edt(~window_mask)
        valid_distances = distance_to_window[interior_space_mask]
        max_dist = np.percentile(valid_distances, 95) # Use 95th percentile to avoid skew from corner cells
        max_dist = max(1, max_dist)
        
        # Score calculation: (1 - normalized distance)
        light_raw_score = 1 - (distance_to_window / max_dist)
        # Apply mask to only score interior space
        light_area_score = (np.sum(light_raw_score * interior_space_mask) / np.sum(interior_space_mask)) * W_LIGHT
        light_score = max(0, min(W_LIGHT, light_area_score))
    else:
        light_score = 0
    
    # --- 2. Ventilation Score (Max W_VENT) ---
    # Check for cross-ventilation (windows on opposing sides)
    external_windows_x = np.sum(window_mask[:, 0]) + np.sum(window_mask[:, -1])
    external_windows_y = np.sum(window_mask[0, :]) + np.sum(window_mask[-1, :])
    
    # Score is higher if windows are on opposing sides (x AND y)
    ventilation_score = 0
    if external_windows_x > 0 and external_windows_y > 0:
        ventilation_score = 25 # High cross-ventilation
    elif external_windows_x > 0 or external_windows_y > 0:
        ventilation_score = 15 # Partial ventilation
    
    # Max score is W_VENT
    ventilation_score = min(W_VENT, ventilation_score)

    # --- 3. Efficiency/Customization Score (Max W_EFFICIENCY) ---
    efficiency_score = 0
    
    # Customization Bonus: 'Energy Saving' mode prioritizes efficiency
    if requirements.get('mode') == 'Energy Saving':
         efficiency_score += 15 # Substantial bonus for energy focus
    
    # Eco-Material Suggestion Bonus
    if requirements.get('eco_materials', False):
        efficiency_score += 10 # Bonus for eco-conscious material selection

    # Utilization Rate Bonus (from original logic)
    room_stats = calculate_room_stats(grid, total_area_sqft)
    utilization_rate = room_stats.get('utilization_rate', 50)
    efficiency_score += min(5, (utilization_rate - 50) / 10) # 0.5 points per 1% above 50% utilization

    efficiency_score = max(0, min(W_EFFICIENCY, efficiency_score))
    
    # --- 4. Total Score Calculation ---
    sustainability_score = light_score + ventilation_score + efficiency_score
    
    # Clamp score between 0 and 100
    sustainability_score = max(0, min(100, sustainability_score))
    
    # Projected savings (simplified linear relationship to score)
    projected_savings = round(sustainability_score * 0.4 + utilization_rate * 0.2, 1) 
    
    return {
        'score': round(sustainability_score, 1),
        'light_score': round(light_score, 1),
        'ventilation_score': round(ventilation_score, 1),
        'efficiency_score': round(efficiency_score, 1),
        'projected_savings_percent': max(10, min(60, projected_savings)) # Clamp for realistic range
    }

# This class was causing the NameError. It must be defined globally.
class RealDatasetLoader:
    def __init__(self):
        self.training_data = self.load_training_data()
    
    def load_training_data(self):
        """Load or process training data"""
        processed_file = 'datasets/floor-plan-dataset/processed/training_data.json'
        
        if os.path.exists(processed_file):
            try:
                with open(processed_file, 'r') as f:
                    return json.load(f)
            except:
                print("❌ Error loading training data, using empty dataset")
                return []
        else:
            print("📝 No processed dataset found, using empty dataset")
            return []
    
    def get_training_samples(self, count=100):
        """Get training samples for model training"""
        samples = []
        for sample in self.training_data[:count]:
            layout = np.array(sample['layout'])
            requirements = sample['requirements']
            samples.append((layout, requirements))
        return samples

class RuleBasedEngine:
    # ... (Keep existing __init__ and apply_rules definitions, but update the body)

    def __init__(self):
        self.room_sizes = {
            'bedroom': {'min': 12, 'preferred': 16},
            'bathroom': {'min': 6, 'preferred': 8},
            'living': {'min': 20, 'preferred': 25}
        }
    
    def apply_rules(self, layout, requirements, total_area_sqft=0):
        """Apply architectural rules to optimize layout based on requirements."""
        height, width = layout.shape
        optimized = layout.copy().astype(np.float64)
        
        # Ensure border walls
        optimized[0, :] = 1
        optimized[-1, :] = 1
        optimized[:, 0] = 1
        optimized[:, -1] = 1
        
        bedrooms = requirements.get('bedrooms', 1)
        bathrooms = requirements.get('bathrooms', 1)
        
        # Core Room Placement
        self.place_bedrooms(optimized, bedrooms)
        self.place_bathrooms(optimized, bathrooms)
        self.place_living_area(optimized)
        self.place_kitchen(optimized)
        self.add_hallways(optimized)
        
        # NEW: Place Windows for sustainability scoring
        # Place windows on the exterior walls (0, width-1, height-1, 0)
        self.place_windows(optimized, requirements)
        
        return optimized.astype(np.int32)
    
    def place_windows(self, layout, requirements):
        """Place windows (code 6) on exterior walls based on mode."""
        height, width = layout.shape
        mode = requirements.get('mode', 'Standard')
        
        # 1. Base window count
        min_windows = 4
        
        # 'Energy Saving' mode may require fewer/smaller windows facing East/West,
        # but for simplicity here, we maximize cross-ventilation.
        
        # 2. Place windows symmetrically (good for ventilation)
        
        # Top wall (Row 0)
        layout[0, width//4] = 6
        layout[0, 3*width//4] = 6
        
        # Bottom wall (Row height-1)
        layout[height-1, width//4] = 6
        layout[height-1, 3*width//4] = 6
        
        # Left wall (Col 0)
        layout[height//4, 0] = 6
        
        # Right wall (Col width-1)
        layout[3*height//4, width-1] = 6
        
        # If 'Accessibility' mode, ensure wide doors (not windows, but part of the general flow)
        if mode == 'Accessibility':
            # Ensure large central living area, which will be handled by place_living_area
            pass

    # --- (Keep existing methods: place_bedrooms, place_bathrooms, etc. below) ---
    
    def place_bedrooms(self, layout, count):
        """Place bedrooms professionally"""
        height, width = layout.shape
        
        if count == 1:
            # Single bedroom (master)
            start_row = height // 4
            end_row = 3 * height // 4
            start_col = 2
            end_col = width // 3
            if end_row > start_row and end_col > start_col:
                layout[start_row:end_row, start_col:end_col] = 2
            
        elif count >= 2:
            # Multiple bedrooms
            room_height = max(4, (height - 4) // count)
            for i in range(count):
                start_row = 2 + i * (room_height + 1)
                end_row = min(start_row + room_height, height - 2)
                start_col = 2
                end_col = width // 3
                
                if end_row > start_row and end_col > start_col:
                    layout[start_row:end_row, start_col:end_col] = 2
    
    def place_bathrooms(self, layout, count):
        """Place bathrooms professionally"""
        height, width = layout.shape
        
        for i in range(count):
            if i == 0:
                # Attached to master bedroom
                start_row = height // 4
                end_row = min(start_row + 6, height - 2)
                start_col = width // 3 + 1
                end_col = min(start_col + 5, width - 2)
            else:
                # Additional bathrooms
                start_row = 2 + i * 6
                end_row = min(start_row + 5, height - 2)
                start_col = width - 6
                end_col = width - 1
            
            if end_row > start_row and end_col > start_col:
                layout[start_row:end_row, start_col:end_col] = 4
    
    def place_living_area(self, layout):
        """Place living area"""
        height, width = layout.shape
        
        start_row = max(2, height // 4)
        end_row = min(3 * height // 4, height - 2)
        start_col = width // 3
        end_col = 2 * width // 3
        
        if end_row > start_row and end_col > start_col:
            layout[start_row:end_row, start_col:end_col] = 3
    
    def place_kitchen(self, layout):
        """Place kitchen"""
        height, width = layout.shape
        
        start_row = max(2, height - 8)
        end_row = height - 2
        start_col = max(2, width - 10)
        end_col = width - 2
        
        if end_row > start_row and end_col > start_col:
            layout[start_row:end_row, start_col:end_col] = 5
    
    def add_hallways(self, layout):
        """Add connecting hallways"""
        height, width = layout.shape
        
        # Main hallway
        hall_row = height // 2
        if 0 < hall_row < height - 1:
            start_col = max(1, width // 3)
            end_col = min(2 * width // 3, width - 1)
            layout[hall_row, start_col:end_col] = 0

class DimensionAwareGenerator:
    def __init__(self):
        self.room_standards = ROOM_STANDARDS
        self.grid_size = 64
        self.dataset_loader = RealDatasetLoader()
        
    def generate_from_dimensions(self, length_ft, width_ft, requirements):
        """Generate floor plan based on real dimensions using learned patterns"""
        total_area = length_ft * width_ft
        
        # Calculate grid dimensions (1 cell = 1 foot)
        grid_length = min(self.grid_size, length_ft)
        grid_width = min(self.grid_size, width_ft)
        
        # Get similar layouts from dataset
        similar_layouts = self.find_similar_layouts(requirements, total_area)
        
        if similar_layouts:
            # Use learned patterns from dataset
            layout = self.adapt_dataset_layout(similar_layouts[0], grid_width, grid_length, requirements)
        else:
            # Fallback to rule-based generation
            layout = self.place_rooms_with_dimensions(grid_width, grid_length, requirements)
        
        # Apply the full rule engine with windows and mode-aware placement
        engine = RuleBasedEngine()
        layout = engine.apply_rules(layout, requirements, total_area)
        
        return layout, total_area
    
    def find_similar_layouts(self, requirements, total_area):
        """Find similar floor plans from the dataset"""
        samples = self.dataset_loader.get_training_samples()
        similar = []
        
        target_bedrooms = requirements.get('bedrooms', 2)
        target_bathrooms = requirements.get('bathrooms', 1)
        
        for layout, sample_req in samples:
            sample_bedrooms = sample_req.get('bedrooms', 0)
            sample_bathrooms = sample_req.get('bathrooms', 0)
            
            # Simple similarity scoring
            bedroom_match = abs(sample_bedrooms - target_bedrooms) <= 1
            bathroom_match = abs(sample_bathrooms - target_bathrooms) <= 1
            
            if bedroom_match and bathroom_match:
                similar.append(layout)
        
        return similar[:5]  # Return top 5 matches
    
    def adapt_dataset_layout(self, dataset_layout, target_width, target_length, requirements):
        """Adapt a dataset layout to target dimensions"""
        # Resize to target dimensions
        adapted = cv2.resize(dataset_layout.astype(np.float32), (target_length, target_width), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        
        # Ensure requirements are met
        adapted = self.adjust_room_counts(adapted, requirements)
        
        return adapted
    
    def adjust_room_counts(self, layout, requirements):
        """Adjust room counts to match requirements"""
        current_stats = calculate_room_stats(layout)
        
        # Adjust bedrooms
        bedroom_diff = requirements.get('bedrooms', 1) - current_stats['bedroom']
        if bedroom_diff > 0:
            layout = self.add_rooms(layout, 2, bedroom_diff)
        elif bedroom_diff < 0:
            layout = self.remove_rooms(layout, 2, -bedroom_diff)
        
        # Adjust bathrooms
        bathroom_diff = requirements.get('bathrooms', 1) - current_stats['bathroom']
        if bathroom_diff > 0:
            layout = self.add_rooms(layout, 4, bathroom_diff)
        elif bathroom_diff < 0:
            layout = self.remove_rooms(layout, 4, -bathroom_diff)
        
        return layout
    
    def add_rooms(self, layout, room_type, count):
        """Add rooms of specific type"""
        for _ in range(count):
            empty_spots = np.argwhere(layout == 0)
            if len(empty_spots) > 0:
                spot_index = random.randint(0, len(empty_spots) - 1)
                spot = empty_spots[spot_index]
                # Create room of appropriate size
                room_size = 4 if room_type == 4 else 6  # Bathrooms smaller
                start_row = max(0, spot[0]-room_size//2)
                end_row = min(layout.shape[0], spot[0]+room_size//2)
                start_col = max(0, spot[1]-room_size//2)
                end_col = min(layout.shape[1], spot[1]+room_size//2)
                
                if end_row > start_row and end_col > start_col:
                    layout[start_row:end_row, start_col:end_col] = room_type
        
        return layout
    
    def remove_rooms(self, layout, room_type, count):
        """Remove rooms of specific type"""
        room_mask = layout == room_type
        if np.any(room_mask):
            labeled, num_features = ndimage.label(room_mask)
            
            # Remove smallest rooms first
            room_sizes = []
            for i in range(1, num_features + 1):
                size = np.sum(labeled == i)
                room_sizes.append((i, size))
            
            # Sort by size (smallest first)
            room_sizes.sort(key=lambda x: x[1])
            
            # Remove the smallest ones
            for i in range(min(count, len(room_sizes))):
                room_id = room_sizes[i][0]
                layout[labeled == room_id] = 0
        
        return layout
    
    def place_rooms_with_dimensions(self, grid_width, grid_length, requirements):
        """Rule-based room placement (fallback)"""
        grid = np.zeros((grid_width, grid_length), dtype=int)
        
        # Add border walls
        grid[0, :] = 1
        grid[-1, :] = 1
        grid[:, 0] = 1
        grid[:, -1] = 1
        
        bedrooms = requirements.get('bedrooms', 1)
        bathrooms = requirements.get('bathrooms', 1)
        
        # Simple room placement
        if bedrooms > 0:
            bed_width = min(8, grid_length // 3)
            bed_height = min(6, grid_width // max(2, bedrooms))
            
            for i in range(bedrooms):
                start_row = 2 + i * (bed_height + 1)
                end_row = start_row + bed_height
                start_col = 2
                end_col = start_col + bed_width
                
                if end_row < grid_width - 2 and end_col < grid_length - 2:
                    grid[start_row:end_row, start_col:end_col] = 2
        
        if bathrooms > 0:
            for i in range(bathrooms):
                start_row = 2 + i * 6
                end_row = start_row + 4
                start_col = grid_length - 6
                end_col = grid_length - 2
                
                if end_row < grid_width - 2:
                    grid[start_row:end_row, start_col:end_col] = 4
        
        # Living area in remaining space
        living_start_col = 10 if bedrooms > 0 else 2
        living_end_col = grid_length - 7 if bathrooms > 0 else grid_length - 2
        
        if living_end_col > living_start_col:
            grid[2:grid_width-2, living_start_col:living_end_col] = 3
        
        return grid

class ProfessionalLayoutGenerator:
    def __init__(self):
        self.dimension_generator = DimensionAwareGenerator()
        self.rule_engine = RuleBasedEngine()
    
    def generate_layout(self, requirements, input_type='dimensions', dimensions=None, input_layout=None):
        """Generate professional floor plan layout"""
        
        if input_type == 'dimensions' and dimensions:
            length_ft, width_ft = dimensions
            layout, total_area = self.dimension_generator.generate_from_dimensions(length_ft, width_ft, requirements)
            
            # NEW: Generate multiple options and return the best 3 scored
            layouts_to_score = [layout]
            for _ in range(9): # Generate 9 more options for scoring
                # Simple rotation/flip/shuffle for variety
                new_layout = np.rot90(layout, random.randint(0, 3)).copy()
                if random.choice([True, False]):
                    new_layout = np.flipud(new_layout)
                
                # Re-apply rules to ensure structure integrity
                new_layout = self.rule_engine.apply_rules(new_layout, requirements, total_area)
                layouts_to_score.append(new_layout)

            
            scored_plans = []
            for layout_option in layouts_to_score:
                score_data = calculate_sustainability_score(layout_option, requirements, total_area)
                scored_plans.append({
                    'layout': layout_option,
                    'score': score_data['score'],
                    'score_data': score_data,
                    'stats': calculate_room_stats(layout_option, total_area)
                })

            # Sort by score and return top 3
            scored_plans.sort(key=lambda x: x['score'], reverse=True)
            
            return scored_plans[:3], total_area
            
        elif input_layout is not None:
            # Enhance existing layout
            return self.enhance_existing_layout(input_layout, requirements)
        else:
            # Generate from requirements only
            return self.generate_from_requirements(requirements)
    
    def enhance_existing_layout(self, layout, requirements):
        """Enhance an existing layout (simplified to 1 option for image input)"""
        # Assuming for enhancement, we don't know the exact area
        enhanced = cv2.resize(layout, (40, 40), interpolation=cv2.INTER_NEAREST)
        enhanced = self.rule_engine.apply_rules(enhanced, requirements, 0)
        
        score_data = calculate_sustainability_score(enhanced, requirements, 0)
        stats = calculate_room_stats(enhanced, 0)

        return [{
            'layout': enhanced, 
            'score': score_data['score'], 
            'score_data': score_data,
            'stats': stats
        }], 0 # 0 area for unknown
    
    def generate_from_requirements(self, requirements):
        """Generate layout from requirements only"""
        # Use default dimensions 40x30ft
        return self.generate_layout(requirements, input_type='dimensions', dimensions=(40, 30))

# Initialize professional generator
professional_generator = ProfessionalLayoutGenerator()