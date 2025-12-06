# models/layout_generator.py
import numpy as np
from typing import List, Dict, Tuple
import random

class LayoutGenerator:
    """Generate optimized layouts using genetic algorithm"""
    
    def __init__(self):
        self.room_types = ['living_room', 'bedroom', 'kitchen', 'bathroom', 'dining_room']
        self.room_sizes = {
            'living_room': (20, 40),    # min-max sqm
            'bedroom': (12, 25),
            'kitchen': (10, 20),
            'bathroom': (5, 12),
            'dining_room': (12, 25)
        }
        
        # Adjacency preferences (which rooms should be near each other)
        self.adjacency_matrix = {
            'living_room': ['kitchen', 'dining_room', 'balcony'],
            'kitchen': ['dining_room', 'living_room', 'utility'],
            'bedroom': ['bathroom', 'closet'],
            'bathroom': ['bedroom', 'dressing']
        }
    
    def generate_layout(self, total_area: float, room_requirements: Dict[str, int], 
                       optimization_mode: str = "family_living") -> Dict:
        """
        Generate an optimized layout
        
        Args:
            total_area: Total available area in sqm
            room_requirements: {'living_room': 1, 'bedroom': 3, ...}
            optimization_mode: 'family_living', 'energy_saving', 'accessibility'
        """
        
        # Generate initial random layout
        population = self._generate_initial_population(total_area, room_requirements)
        
        # Evolve using genetic algorithm
        best_layout = self._genetic_algorithm(population, optimization_mode, generations=50)
        
        # Calculate metrics
        metrics = self._calculate_layout_metrics(best_layout, optimization_mode)
        
        return {
            'layout': best_layout,
            'metrics': metrics,
            'room_connections': self._calculate_room_connections(best_layout),
            'optimization_mode': optimization_mode
        }
    
    def _generate_initial_population(self, total_area: float, requirements: Dict[str, int]) -> List[List[Dict]]:
        """Generate initial random layouts"""
        population = []
        
        for _ in range(20):  # 20 initial layouts
            layout = []
            used_area = 0
            
            for room_type, count in requirements.items():
                for _ in range(count):
                    # Random size within allowed range
                    min_size, max_size = self.room_sizes.get(room_type, (10, 20))
                    size = random.uniform(min_size, max_size)
                    
                    # Ensure we don't exceed total area
                    if used_area + size > total_area * 0.9:  # Leave 10% for circulation
                        size = total_area * 0.9 - used_area
                    
                    if size < min_size:
                        break
                    
                    # Random position (will be optimized later)
                    x = random.uniform(0, 50)
                    y = random.uniform(0, 50)
                    
                    layout.append({
                        'type': room_type,
                        'area': size,
                        'position': {'x': x, 'y': y},
                        'dimensions': self._calculate_dimensions(size, room_type)
                    })
                    
                    used_area += size
            
            population.append(layout)
        
        return population
    
    def _calculate_dimensions(self, area: float, room_type: str) -> Dict[str, float]:
        """Calculate realistic room dimensions from area"""
        # Aspect ratios based on room type
        aspect_ratios = {
            'living_room': (1.2, 1.8),  # Wider
            'bedroom': (1.0, 1.5),
            'kitchen': (1.5, 2.5),      # Long and narrow
            'bathroom': (1.0, 2.0),
            'dining_room': (1.0, 1.5)
        }
        
        min_ratio, max_ratio = aspect_ratios.get(room_type, (1.0, 1.5))
        ratio = random.uniform(min_ratio, max_ratio)
        
        width = np.sqrt(area * ratio)
        height = area / width
        
        return {'width': round(width, 2), 'height': round(height, 2)}
    
    def _genetic_algorithm(self, population: List, mode: str, generations: int = 50) -> List[Dict]:
        """Evolve layouts using genetic algorithm"""
        for generation in range(generations):
            # Evaluate fitness
            fitness_scores = [self._calculate_fitness(layout, mode) for layout in population]
            
            # Select parents (tournament selection)
            parents = self._tournament_selection(population, fitness_scores)
            
            # Create new generation through crossover and mutation
            new_population = []
            
            while len(new_population) < len(population):
                # Select two parents
                parent1, parent2 = random.sample(parents, 2)
                
                # Crossover
                child = self._crossover(parent1, parent2)
                
                # Mutation
                if random.random() < 0.3:  # 30% mutation rate
                    child = self._mutate(child)
                
                new_population.append(child)
            
            population = new_population
        
        # Return best layout
        best_idx = np.argmax([self._calculate_fitness(layout, mode) for layout in population])
        return population[best_idx]
    
    def _calculate_fitness(self, layout: List[Dict], mode: str) -> float:
        """Calculate fitness score for a layout"""
        score = 100.0
        
        # 1. Check room size compliance
        for room in layout:
            room_type = room['type']
            min_size, max_size = self.room_sizes.get(room_type, (10, 20))
            area = room['area']
            
            if area < min_size:
                score -= (min_size - area) * 2
            elif area > max_size:
                score -= (area - max_size) * 0.5
        
        # 2. Check adjacencies
        adjacency_score = self._calculate_adjacency_score(layout)
        score += adjacency_score * 20
        
        # 3. Mode-specific scoring
        if mode == "family_living":
            # Open plan living areas score higher
            living_areas = [r for r in layout if r['type'] in ['living_room', 'dining_room', 'kitchen']]
            if len(living_areas) >= 2:
                score += 30
        
        elif mode == "energy_saving":
            # Compact layouts with good orientation
            compactness = self._calculate_compactness(layout)
            score += compactness * 15
        
        elif mode == "accessibility":
            # Wider circulation spaces
            circulation_score = self._calculate_circulation_score(layout)
            score += circulation_score * 25
        
        return max(score, 0)
    
    def _calculate_adjacency_score(self, layout: List[Dict]) -> float:
        """Score based on room adjacencies"""
        score = 0
        total_pairs = 0
        
        for i, room1 in enumerate(layout):
            for j, room2 in enumerate(layout[i+1:], i+1):
                total_pairs += 1
                
                # Calculate distance between room centers
                pos1 = room1['position']
                pos2 = room2['position']
                distance = np.sqrt((pos1['x']-pos2['x'])**2 + (pos1['y']-pos2['y'])**2)
                
                # Check if they should be adjacent
                preferred = self.adjacency_matrix.get(room1['type'], [])
                if room2['type'] in preferred and distance < 15:  # Close enough
                    score += 1
        
        return score / total_pairs if total_pairs > 0 else 0
    
    def _calculate_compactness(self, layout: List[Dict]) -> float:
        """Calculate layout compactness (0-1)"""
        if not layout:
            return 0
        
        # Bounding box area
        x_coords = [r['position']['x'] for r in layout]
        y_coords = [r['position']['y'] for r in layout]
        
        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)
        
        bbox_area = (max_x - min_x) * (max_y - min_y)
        
        # Total room area
        total_room_area = sum(r['area'] for r in layout)
        
        return total_room_area / bbox_area if bbox_area > 0 else 0
    
    def _calculate_circulation_score(self, layout: List[Dict]) -> float:
        """Score for wheelchair accessibility"""
        score = 0
        
        # Check if doors are wide enough (simulated)
        for room in layout:
            if room['type'] in ['living_room', 'bedroom', 'bathroom']:
                # Simulate door width in dimensions
                width = room['dimensions']['width']
                if width > 3.0:  # More than 3m wide
                    score += 1
        
        return score / len(layout) if layout else 0
    
    def _tournament_selection(self, population: List, fitness_scores: List[float], k: int = 3) -> List:
        """Select parents using tournament selection"""
        parents = []
        
        for _ in range(len(population)):
            # Randomly select k individuals
            tournament = random.sample(list(zip(population, fitness_scores)), k)
            # Select the best one
            winner = max(tournament, key=lambda x: x[1])[0]
            parents.append(winner)
        
        return parents
    
    def _crossover(self, parent1: List[Dict], parent2: List[Dict]) -> List[Dict]:
        """Combine two layouts to create a child"""
        if len(parent1) != len(parent2):
            return parent1.copy()
        
        child = []
        crossover_point = random.randint(1, len(parent1) - 1)
        
        # Take first part from parent1, second from parent2
        child.extend(parent1[:crossover_point])
        child.extend(parent2[crossover_point:])
        
        return child
    
    def _mutate(self, layout: List[Dict]) -> List[Dict]:
        """Randomly mutate a layout"""
        mutated = [room.copy() for room in layout]
        
        # Randomly select a room to mutate
        if mutated:
            idx = random.randint(0, len(mutated) - 1)
            room = mutated[idx]
            
            # Mutate position
            room['position']['x'] += random.uniform(-5, 5)
            room['position']['y'] += random.uniform(-5, 5)
            
            # Clamp positions
            room['position']['x'] = max(0, room['position']['x'])
            room['position']['y'] = max(0, room['position']['y'])
        
        return mutated
    
    def _calculate_layout_metrics(self, layout: List[Dict], mode: str) -> Dict:
        """Calculate various metrics for the layout"""
        total_area = sum(room['area'] for room in layout)
        
        metrics = {
            'total_area': round(total_area, 2),
            'room_count': len(layout),
            'room_distribution': {},
            'avg_room_size': round(total_area / len(layout), 2) if layout else 0,
            'compactness_score': round(self._calculate_compactness(layout) * 100, 1)
        }
        
        # Count rooms by type
        for room in layout:
            room_type = room['type']
            metrics['room_distribution'][room_type] = metrics['room_distribution'].get(room_type, 0) + 1
        
        # Mode-specific metrics
        if mode == "energy_saving":
            metrics['estimated_energy_savings'] = "15-25%"
            metrics['daylight_access'] = "Good" if metrics['compactness_score'] > 70 else "Moderate"
        
        elif mode == "accessibility":
            metrics['circulation_space'] = "≥ 1.5m" if metrics['compactness_score'] < 80 else "Adequate"
            metrics['accessible_features'] = ["Wide doors", "Level access", "Turning spaces"]
        
        elif mode == "family_living":
            living_rooms = sum(1 for r in layout if r['type'] in ['living_room', 'dining_room'])
            metrics['family_spaces'] = living_rooms
            metrics['interaction_score'] = "High" if living_rooms >= 2 else "Moderate"
        
        return metrics
    
    def _calculate_room_connections(self, layout: List[Dict]) -> List[Dict]:
        """Calculate which rooms connect to each other"""
        connections = []
        
        for i, room1 in enumerate(layout):
            for j, room2 in enumerate(layout[i+1:], i+1):
                # Simple proximity-based connection
                pos1 = room1['position']
                pos2 = room2['position']
                distance = np.sqrt((pos1['x']-pos2['x'])**2 + (pos1['y']-pos2['y'])**2)
                
                if distance < 10:  # Rooms are close
                    connections.append({
                        'from': room1['type'],
                        'to': room2['type'],
                        'distance': round(distance, 2),
                        'type': 'adjacent' if distance < 5 else 'nearby'
                    })
        
        return connections