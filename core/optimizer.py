# core/optimizer.py - AI Layout Optimization
import numpy as np
from typing import Dict, List, Any
import json

class LayoutOptimizer:
    """
    AI-powered layout optimization for different use cases
    """
    
    def __init__(self):
        self.optimization_rules = self._load_optimization_rules()
        
    def generate_layouts(self, analysis: Dict, mode: str = "family_living") -> Dict:
        """
        Generate optimized layouts based on analysis and mode
        """
        original_layout = analysis
        
        # Get optimization rules for the selected mode
        rules = self.optimization_rules.get(mode, {})
        
        # Generate optimizations
        optimized_layout = self._apply_optimization(original_layout, rules)
        
        # Generate alternative layouts
        alternatives = self._generate_alternatives(original_layout, mode)
        
        return {
            "mode": mode,
            "description": rules.get("description", ""),
            "optimized_layout": optimized_layout,
            "alternative_layouts": alternatives,
            "changes_summary": self._generate_changes_summary(original_layout, optimized_layout),
            "estimated_impact": self._estimate_impact(original_layout, optimized_layout, mode)
        }
    
    def _load_optimization_rules(self) -> Dict:
        """Load optimization rules for different modes"""
        return {
            "family_living": {
                "description": "Family-focused layout maximizing interaction spaces",
                "priorities": ["open_plan", "safety", "storage", "flexibility"],
                "room_adjacencies": {
                    "kitchen": ["dining_room", "living_room"],
                    "living_room": ["kitchen", "dining_room", "garden"],
                    "master_bedroom": ["bathroom", "walk_in_closet"]
                },
                "min_room_sizes": {
                    "living_room": 20,
                    "kitchen": 12,
                    "bedroom": 12,
                    "bathroom": 5
                },
                "open_plan_score": 0.8,
                "privacy_zones": ["bedrooms", "home_office"]
            },
            "energy_saving": {
                "description": "Energy-efficient layout maximizing natural resources",
                "priorities": ["daylight", "ventilation", "insulation", "solar_gain"],
                "orientation_rules": {
                    "living_rooms": "south",
                    "bedrooms": "east",
                    "kitchen": "north",
                    "service_rooms": "west"
                },
                "window_requirements": {
                    "window_to_wall_ratio": 0.3,
                    "south_facing_percentage": 0.6,
                    "operable_windows": 0.7
                },
                "thermal_mass_placement": ["north_walls", "internal_walls"],
                "shading_requirements": {
                    "summer_shading": "required",
                    "winter_sun_access": "required"
                }
            },
            "accessibility": {
                "description": "Universal design for all ages and abilities",
                "priorities": ["circulation", "reach_ranges", "safety", "independence"],
                "clearance_requirements": {
                    "door_width": 0.9,  # meters
                    "hallway_width": 1.2,
                    "turning_circle": 1.5,
                    "bathroom_clearance": 0.8
                },
                "zero_barrier": {
                    "step_free_entries": True,
                    "level_thresholds": True,
                    "ramp_slope": "1:12"
                },
                "accessible_features": [
                    "lever_handles",
                    "touchless_faucets",
                    "adjustable_countertops",
                    "roll_in_showers"
                ],
                "safety_features": [
                    "grab_bars",
                    "non_slip_flooring",
                    "emergency_alert",
                    "good_lighting"
                ]
            },
            "compact": {
                "description": "Space-efficient urban living",
                "priorities": ["multifunction", "storage", "vertical_space", "flexibility"],
                "space_saving_features": [
                    "foldable_furniture",
                    "loft_beds",
                    "wall_beds",
                    "expandable_tables"
                ],
                "minimal_sizes": {
                    "studio": 25,
                    "1bhk": 40,
                    "2bhk": 55
                },
                "shared_spaces": ["kitchenette", "flex_room", "compact_bath"]
            },
            "luxury": {
                "description": "High-end luxury living experience",
                "priorities": ["privacy", "amenities", "entertainment", "service"],
                "premium_spaces": [
                    "walk_in_closets",
                    "ensuite_bathrooms",
                    "home_theater",
                    "wine_cellar"
                ],
                "entertainment_zones": ["bar", "game_room", "home_gym", "spa"],
                "service_zones": ["butlers_pantry", "mud_room", "laundry_room"]
            }
        }
    
    def _apply_optimization(self, layout: Dict, rules: Dict) -> Dict:
        """Apply optimization rules to generate new layout"""
        optimized = layout.copy()
        
        # Apply room rearrangements
        if "rooms" in layout:
            optimized["rooms"] = self._rearrange_rooms(layout["rooms"], rules)
        
        # Apply window/door optimizations
        if "openings" in layout:
            optimized["openings"] = self._optimize_openings(layout["openings"], rules)
        
        # Calculate new metrics
        optimized["optimization_metrics"] = self._calculate_optimization_metrics(optimized, rules)
        
        return optimized
    
    def _rearrange_rooms(self, rooms: List[Dict], rules: Dict) -> List[Dict]:
        """Rearrange rooms according to optimization rules"""
        rearranged = rooms.copy()
        
        # Sort rooms by priority
        if "priorities" in rules:
            priority_order = rules["priorities"]
            # Simple demo: reorder rooms based on type
            room_order = {
                "living_room": 1,
                "kitchen": 2,
                "bedroom": 3,
                "bathroom": 4,
                "dining_room": 5
            }
            rearranged.sort(key=lambda x: room_order.get(x["type"], 99))
        
        # Adjust room sizes if needed
        min_sizes = rules.get("min_room_sizes", {})
        for room in rearranged:
            room_type = room["type"]
            if room_type in min_sizes:
                min_area = min_sizes[room_type]
                if room["area_sqm"] < min_area:
                    room["area_sqm"] = min_area
                    room["optimized"] = True
        
        return rearranged
    
    def _optimize_openings(self, openings: Dict, rules: Dict) -> Dict:
        """Optimize window and door placements"""
        optimized = openings.copy()
        
        # Add more windows for energy saving mode
        if "energy_saving" in rules.get("description", "").lower():
            # Simulate adding windows
            if "windows" in optimized:
                optimized["windows"].extend([
                    {"position": {"x": 100, "y": 150}, "size": {"width": 80, "height": 120}},
                    {"position": {"x": 300, "y": 150}, "size": {"width": 80, "height": 120}}
                ])
                optimized["window_optimization"] = "increased_for_daylight"
        
        # Widen doors for accessibility
        if "accessibility" in rules.get("description", "").lower():
            if "doors" in optimized:
                for door in optimized["doors"]:
                    if door["length"] < 90:  # Less than 90cm
                        door["length"] = 90
                        door["accessible"] = True
        
        return optimized
    
    def _generate_alternatives(self, layout: Dict, mode: str) -> List[Dict]:
        """Generate 2-3 alternative layout options"""
        alternatives = []
        
        # Alternative 1: More compact version
        if mode != "compact":
            compact_alt = layout.copy()
            if "rooms" in compact_alt:
                for room in compact_alt["rooms"]:
                    room["area_sqm"] *= 0.85  # Reduce by 15%
            compact_alt["description"] = f"More compact {mode} version"
            alternatives.append(compact_alt)
        
        # Alternative 2: Expanded version
        expanded_alt = layout.copy()
        if "rooms" in expanded_alt:
            for room in expanded_alt["rooms"]:
                if room["type"] in ["living_room", "master_bedroom"]:
                    room["area_sqm"] *= 1.2  # Increase by 20%
        expanded_alt["description"] = f"Expanded {mode} version"
        alternatives.append(expanded_alt)
        
        # Alternative 3: Rearranged version
        rearranged_alt = layout.copy()
        if "rooms" in rearranged_alt and len(rearranged_alt["rooms"]) > 1:
            # Swap first two rooms
            rearranged_alt["rooms"][0], rearranged_alt["rooms"][1] = \
                rearranged_alt["rooms"][1], rearranged_alt["rooms"][0]
            rearranged_alt["description"] = f"Rearranged {mode} version"
            alternatives.append(rearranged_alt)
        
        return alternatives[:3]  # Return max 3 alternatives
    
    def _generate_changes_summary(self, original: Dict, optimized: Dict) -> List[str]:
        """Generate summary of changes made"""
        changes = []
        
        # Compare room areas
        if "rooms" in original and "rooms" in optimized:
            orig_rooms = original["rooms"]
            opt_rooms = optimized["rooms"]
            
            if len(orig_rooms) == len(opt_rooms):
                for i, (orig, opt) in enumerate(zip(orig_rooms, opt_rooms)):
                    if abs(orig.get("area_sqm", 0) - opt.get("area_sqm", 0)) > 1:
                        changes.append(
                            f"Room {i+1} ({opt['type']}) size adjusted: "
                            f"{orig.get('area_sqm', 0)} → {opt.get('area_sqm', 0)} sqm"
                        )
        
        # Check for added windows/doors
        if "openings" in optimized:
            if "window_optimization" in optimized["openings"]:
                changes.append("Increased window area for better daylight")
            if any(door.get("accessible", False) for door in optimized["openings"].get("doors", [])):
                changes.append("Doors widened for accessibility")
        
        if not changes:
            changes.append("Minor optimizations applied for better flow")
        
        return changes
    
    def _estimate_impact(self, original: Dict, optimized: Dict, mode: str) -> Dict:
        """Estimate the impact of optimization"""
        impact = {
            "estimated_construction_cost_change": "0%",
            "estimated_energy_savings": "0%",
            "estimated_space_efficiency": "+0%",
            "estimated_comfort_improvement": "+0%"
        }
        
        # Mode-specific impact estimates
        if mode == "energy_saving":
            impact.update({
                "estimated_energy_savings": "15-25%",
                "estimated_comfort_improvement": "+30%",
                "key_benefits": ["Better daylight", "Natural ventilation", "Thermal comfort"]
            })
        elif mode == "accessibility":
            impact.update({
                "estimated_construction_cost_change": "+5-10%",
                "estimated_comfort_improvement": "+40%",
                "key_benefits": ["Barrier-free access", "Safety features", "Future-proofing"]
            })
        elif mode == "family_living":
            impact.update({
                "estimated_space_efficiency": "+15%",
                "estimated_comfort_improvement": "+25%",
                "key_benefits": ["Better family interaction", "Flexible spaces", "Child safety"]
            })
        elif mode == "compact":
            impact.update({
                "estimated_construction_cost_change": "-10-15%",
                "estimated_space_efficiency": "+25%",
                "key_benefits": ["Cost effective", "Urban friendly", "Easy maintenance"]
            })
        elif mode == "luxury":
            impact.update({
                "estimated_construction_cost_change": "+20-30%",
                "estimated_comfort_improvement": "+50%",
                "key_benefits": ["Premium amenities", "Maximum privacy", "Entertainment ready"]
            })
        
        return impact
    
    def _calculate_optimization_metrics(self, layout: Dict, rules: Dict) -> Dict:
        """Calculate optimization-specific metrics"""
        metrics = {
            "rules_applied": list(rules.keys())[:5],
            "compliance_score": 0,
            "improvement_areas": []
        }
        
        # Calculate compliance score
        compliance_items = 0
        compliant_items = 0
        
        # Check room sizes compliance
        if "rooms" in layout and "min_room_sizes" in rules:
            min_sizes = rules["min_room_sizes"]
            for room in layout["rooms"]:
                if room["type"] in min_sizes:
                    compliance_items += 1
                    if room["area_sqm"] >= min_sizes[room["type"]]:
                        compliant_items += 1
        
        # Calculate score
        if compliance_items > 0:
            metrics["compliance_score"] = round((compliant_items / compliance_items) * 100, 1)
        
        # Identify improvement areas
        if metrics["compliance_score"] < 80:
            metrics["improvement_areas"].append("Room sizes below recommended minimum")
        
        if "openings" in layout:
            windows = layout["openings"].get("windows", [])
            if len(windows) < 4:
                metrics["improvement_areas"].append("Consider adding more windows for natural light")
        
        return metrics