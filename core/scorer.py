# core/scorer.py - Sustainability Scoring System
import numpy as np
from typing import Dict, List
from datetime import datetime

class SustainabilityScorer:
    """
    Calculate sustainability scores and environmental impact
    """
    
    def __init__(self):
        self.weight_factors = {
            'energy': 0.30,
            'materials': 0.25,
            'water': 0.15,
            'indoor_environment': 0.20,
            'innovation': 0.10
        }
        
        self.benchmarks = self._load_benchmarks()
    
    def calculate(self, analysis: Dict, materials: List[str] = None) -> Dict:
        """
        Calculate comprehensive sustainability assessment
        """
        # Extract metrics from analysis
        metrics = self._extract_metrics(analysis)
        
        # Calculate category scores
        category_scores = {
            'energy_efficiency': self._calculate_energy_score(metrics),
            'material_sustainability': self._calculate_material_score(materials),
            'water_management': self._calculate_water_score(metrics),
            'indoor_environmental_quality': self._calculate_ieq_score(metrics),
            'innovation_design': self._calculate_innovation_score(analysis)
        }
        
        # Calculate overall score
        overall_score = sum(
            score * self.weight_factors[category]
            for category, score in category_scores.items()
        )
        
        # Calculate environmental impact
        environmental_impact = self._calculate_environmental_impact(metrics, materials)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(category_scores)
        
        # Certification level
        certification = self._determine_certification(overall_score)
        
        return {
            'overall_score': round(overall_score, 1),
            'category_scores': {k: round(v, 1) for k, v in category_scores.items()},
            'environmental_impact': environmental_impact,
            'certification': certification,
            'recommendations': recommendations,
            'breakdown': self._get_score_breakdown(category_scores),
            'timestamp': datetime.now().isoformat()
        }
    
    def _load_benchmarks(self) -> Dict:
        """Load sustainability benchmarks"""
        return {
            'energy': {
                'excellent': 85,
                'good': 70,
                'average': 50,
                'poor': 30
            },
            'materials': {
                'excellent': 80,
                'good': 65,
                'average': 45,
                'poor': 25
            },
            'water': {
                'excellent': 90,
                'good': 75,
                'average': 55,
                'poor': 35
            }
        }
    
    def _extract_metrics(self, analysis: Dict) -> Dict:
        """Extract metrics from floor plan analysis"""
        metrics = {
            'window_to_wall_ratio': analysis.get('layout_metrics', {}).get('window_to_wall_ratio', 0),
            'compactness': analysis.get('layout_metrics', {}).get('compactness_score', 0),
            'total_area': analysis.get('layout_metrics', {}).get('total_area_sqm', 0),
            'room_count': analysis.get('layout_metrics', {}).get('total_rooms', 0),
            'avg_room_size': analysis.get('layout_metrics', {}).get('avg_room_size_sqm', 0),
            'connectivity': analysis.get('connectivity', {}).get('avg_connections_per_room', 0)
        }
        
        # Estimate orientation (simplified)
        if 'rooms' in analysis:
            metrics['south_facing_rooms'] = len([r for r in analysis['rooms'] 
                                                if r.get('type') in ['living_room', 'kitchen']])
        
        # Estimate ventilation potential
        if 'openings' in analysis:
            windows = analysis['openings'].get('windows', [])
            doors = analysis['openings'].get('doors', [])
            metrics['ventilation_potential'] = min(100, (len(windows) * 10 + len(doors) * 5))
        
        return metrics
    
    def _calculate_energy_score(self, metrics: Dict) -> float:
        """Calculate energy efficiency score (0-100)"""
        score = 0
        
        # Window performance (daylight)
        wwr = metrics.get('window_to_wall_ratio', 0)
        score += min(wwr * 300, 40)  # Max 40 points
        
        # Compactness (reduces heat loss)
        compactness = metrics.get('compactness', 0)
        score += compactness * 0.3  # Up to 30 points
        
        # Orientation bonus
        south_rooms = metrics.get('south_facing_rooms', 0)
        score += min(south_rooms * 5, 15)  # Max 15 points
        
        # Ventilation potential
        vent = metrics.get('ventilation_potential', 0)
        score += vent * 0.15  # Up to 15 points
        
        return min(score, 100)
    
    def _calculate_material_score(self, materials: List[str]) -> float:
        """Calculate material sustainability score"""
        if not materials:
            return 50  # Default average score
        
        # Material sustainability database (simplified)
        material_scores = {
            'bamboo': 95,
            'recycled_steel': 90,
            'reclaimed_wood': 85,
            'low_voc_paint': 80,
            'concrete': 40,
            'virgin_steel': 30,
            'pvc': 20,
            'formaldehyde_plywood': 15
        }
        
        # Calculate average material score
        scores = []
        for material in materials:
            material_lower = material.lower()
            for key, value in material_scores.items():
                if key in material_lower:
                    scores.append(value)
                    break
            else:
                scores.append(50)  # Default for unknown materials
        
        return np.mean(scores) if scores else 50
    
    def _calculate_water_score(self, metrics: Dict) -> float:
        """Calculate water management score"""
        score = 50  # Base score
        
        # Compact design reduces water distribution losses
        compactness = metrics.get('compactness', 0)
        score += compactness * 0.2  # Up to 20 points
        
        # Smaller footprint reduces water consumption
        area = metrics.get('total_area', 0)
        if area < 100:
            score += 15  # Bonus for small footprint
        elif area > 200:
            score -= 10  # Penalty for large footprint
        
        return min(max(score, 0), 100)
    
    def _calculate_ieq_score(self, metrics: Dict) -> float:
        """Calculate Indoor Environmental Quality score"""
        score = 60  # Base score
        
        # Daylight access
        wwr = metrics.get('window_to_wall_ratio', 0)
        score += wwr * 100  # Up to 30 points
        
        # Ventilation
        vent = metrics.get('ventilation_potential', 0)
        score += vent * 0.2  # Up to 20 points
        
        # Room size adequacy
        avg_size = metrics.get('avg_room_size', 0)
        if avg_size > 15:
            score += 10  # Bonus for spacious rooms
        elif avg_size < 10:
            score -= 10  # Penalty for cramped rooms
        
        return min(max(score, 0), 100)
    
    def _calculate_innovation_score(self, analysis: Dict) -> float:
        """Calculate innovation and design score"""
        score = 50
        
        # Unique features bonus
        unique_rooms = analysis.get('layout_metrics', {}).get('room_variety', 0)
        if unique_rooms > 5:
            score += 20
        
        # Connectivity bonus
        connectivity = analysis.get('connectivity', {}).get('avg_connections_per_room', 0)
        if connectivity > 2:
            score += 15
        
        # Compact design innovation
        compactness = analysis.get('layout_metrics', {}).get('compactness_score', 0)
        if compactness > 80:
            score += 15
        
        return min(score, 100)
    
    def _calculate_environmental_impact(self, metrics: Dict, materials: List[str]) -> Dict:
        """Calculate environmental impact metrics"""
        area = metrics.get('total_area', 100)
        
        # Estimated calculations
        estimated_co2_reduction = area * 15  # kg CO2/year
        estimated_energy_savings = area * 120  # kWh/year
        estimated_water_savings = area * 500  # liters/year
        
        # Material impact
        material_impact = "medium"
        if materials and