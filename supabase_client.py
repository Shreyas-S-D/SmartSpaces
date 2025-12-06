# supabase_client.py
import os
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

class SupabaseManager:
    def __init__(self):
        self.url = os.getenv("SUPABASE_URL", "https://your-project.supabase.co")
        self.key = os.getenv("SUPABASE_KEY", "your-anon-key")
        self.client: Client = create_client(self.url, self.key)
    
    def save_analysis(self, analysis_data):
        """Save analysis results to Supabase"""
        try:
            data = {
                'analysis_id': analysis_data['analysis_id'],
                'filename': analysis_data.get('filename', ''),
                'mode': analysis_data.get('mode', {}).get('name', ''),
                'sustainability_score': analysis_data['sustainability_score'],
                'room_count': analysis_data['room_count'],
                'total_area': analysis_data['total_area'],
                'co2_reduction': analysis_data['environmental_impact']['co2_reduction'],
                'energy_savings': analysis_data['environmental_impact']['energy_savings'],
                'water_savings': analysis_data['environmental_impact']['water_savings'],
                'materials': analysis_data['materials'],
                'recommendations': analysis_data['recommendations'],
                'created_at': analysis_data['timestamp']
            }
            
            response = self.client.table('analyses').insert(data).execute()
            print(f"✅ Saved to Supabase: {analysis_data['analysis_id']}")
            return response.data[0] if response.data else None
            
        except Exception as e:
            print(f"❌ Supabase error: {e}")
            return None
    
    def get_recent_analyses(self, limit=5):
        """Get recent analyses for dashboard"""
        try:
            response = self.client.table('analyses')\
                .select('*')\
                .order('created_at', desc=True)\
                .limit(limit)\
                .execute()
            return response.data
        except Exception as e:
            print(f"❌ Supabase fetch error: {e}")
            return []
    
    def get_leaderboard(self):
        """Get top sustainable designs"""
        try:
            response = self.client.table('analyses')\
                .select('*')\
                .order('sustainability_score', desc=True)\
                .limit(10)\
                .execute()
            return response.data
        except Exception as e:
            print(f"❌ Supabase leaderboard error: {e}")
            return []

# Singleton instance
supabase_manager = SupabaseManager()