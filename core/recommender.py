# core/recommender.py
import json
import csv
from pathlib import Path
from typing import Dict, List, Optional

class MaterialRecommender:
    """Recommend eco-friendly construction materials"""
    
    def __init__(self, materials_db: str = "data/materials.csv"):
        self.materials = self._load_materials(materials_db)
        self.regional_materials = self._load_regional_data()
    
    def recommend(self, analysis: Dict, location: str = "urban", 
                 budget: str = "medium", style: str = "modern") -> List[Dict]:
        """
        Recommend materials based on multiple factors
        """
        recommendations = []
        
        # Filter by budget
        budget_range = self._get_budget_range(budget)
        filtered = [m for m in self.materials 
                   if budget_range[0] <= m.get('cost_per_sqft', 0) <= budget_range[1]]
        
        # Prioritize local materials
        local_mats = self._get_local_materials(location)
        for mat in filtered:
            score = self._calculate_material_score(mat, analysis, location, style)
            if mat['name'] in local_mats:
                score *= 1.3  # 30% bonus for local materials
            
            recommendations.append({
                **mat,
                'recommendation_score': round(score, 1),
                'local_source': mat['name'] in local_mats
            })
        
        # Sort by score and return top 10
        recommendations.sort(key=lambda x: x['recommendation_score'], reverse=True)
        return recommendations[:10]
    
    def _load_materials(self, db_path: str) -> List[Dict]:
        """Load materials database"""
        materials = []
        
        # Default materials if file doesn't exist
        default_materials = [
            {
                'name': 'Bamboo Flooring',
                'category': 'flooring',
                'co2_per_kg': 1.2,
                'renewable_percentage': 95,
                'cost_per_sqft': 8.5,
                'durability': 8,
                'maintenance': 6,
                'description': 'Fast-growing, sustainable, elegant look'
            },
            {
                'name': 'Recycled Glass Countertops',
                'category': 'countertop',
                'co2_per_kg': 0.8,
                'renewable_percentage': 85,
                'cost_per_sqft': 65.0,
                'durability': 9,
                'maintenance': 8,
                'description': 'Made from post-consumer glass, unique appearance'
            },
            # Add more default materials...
        ]
        
        if Path(db_path).exists():
            try:
                with open(db_path, 'r') as f:
                    reader = csv.DictReader(f)
                    materials = list(reader)
                    # Convert numeric fields
                    for mat in materials:
                        for key in ['co2_per_kg', 'cost_per_sqft', 'durability', 'maintenance']:
                            if key in mat:
                                mat[key] = float(mat[key])
            except:
                materials = default_materials
        else:
            materials = default_materials
        
        return materials
    
    def _load_regional_data(self) -> Dict:
        """Load regional availability data"""
        return {
            'urban': ['Bamboo Flooring', 'Recycled Glass Countertops', 'Low-VOC Paint'],
            'coastal': ['Cork Flooring', 'Teak Wood', 'Stainless Steel'],
            'mountain': ['Stone Cladding', 'Cedar Wood', 'Slate Roofing'],
            'desert': ['Adobe Brick', 'Terracotta', 'Rammed Earth']
        }
    
    def _get_budget_range(self, budget: str) -> tuple:
        ranges = {
            'low': (0, 10),
            'medium': (5, 30),
            'high': (20, 100),
            'luxury': (50, 500)
        }
        return ranges.get(budget, (0, 50))
    
    def _get_local_materials(self, location: str) -> List[str]:
        return self.regional_materials.get(location, [])
    
    def _calculate_material_score(self, material: Dict, analysis: Dict, 
                                 location: str, style: str) -> float:
        """Calculate material suitability score (0-100)"""
        score = 60  # Base score
        
        # CO2 efficiency (lower is better)
        co2_score = max(0, 100 - (material.get('co2_per_kg', 10) * 10))
        score = (score * 0.6) + (co2_score * 0.4)
        
        # Renewable percentage
        renewable = material.get('renewable_percentage', 0)
        score += renewable * 0.3
        
        # Durability bonus
        durability = material.get('durability', 5)
        score += durability * 2
        
        # Maintenance penalty (higher maintenance = lower score)
        maintenance = material.get('maintenance', 5)
        score -= (10 - maintenance) * 1.5
        
        # Budget alignment (already filtered, but give bonus for lower cost)
        cost = material.get('cost_per_sqft', 0)
        if cost < 15:
            score += 10
        elif cost > 50:
            score -= 5
        
        return max(0, min(score, 100))
    
    def get_by_category(self, category: str) -> List[Dict]:
        """Get materials by category"""
        return [m for m in self.materials if m.get('category') == category]
    
    def get_top_eco(self) -> List[Dict]:
        """Get top eco-friendly materials"""
        eco_scored = []
        for mat in self.materials:
            eco_score = (100 - mat.get('co2_per_kg', 10) * 8) + mat.get('renewable_percentage', 0) * 0.5
            eco_scored.append({**mat, 'eco_score': eco_score})
        
        eco_scored.sort(key=lambda x: x['eco_score'], reverse=True)
        return eco_scored[:5]