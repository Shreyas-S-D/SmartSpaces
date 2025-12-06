# simple_app.py - NO IMPORTS ERROR VERSION
import json
import os
import shutil
import uuid
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler

# Create directories
Path("static/uploads").mkdir(parents=True, exist_ok=True)
Path("static/results").mkdir(parents=True, exist_ok=True)

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>SmartSpaces AI - Demo</title>
    <style>
        body { font-family: Arial; padding: 20px; max-width: 800px; margin: 0 auto; }
        h1 { color: #667eea; }
        .upload-box { border: 2px dashed #667eea; padding: 40px; text-align: center; margin: 20px 0; border-radius: 10px; }
        button { background: #667eea; color: white; border: none; padding: 12px 24px; border-radius: 5px; cursor: pointer; }
        .results { background: #f5f5f5; padding: 20px; border-radius: 10px; margin-top: 20px; display: none; }
    </style>
</head>
<body>
    <h1>🏠 SmartSpaces AI - DEMO</h1>
    <p>AI-powered sustainable architectural planning</p>
    
    <div class="upload-box">
        <h3>📁 Upload Floor Plan (DEMO MODE)</h3>
        <p>This is a demo. In full version: AI analyzes rooms, optimizes layout, scores sustainability.</p>
        
        <form id="uploadForm">
            <input type="file" id="fileInput" accept="image/*"><br><br>
            <select id="mode">
                <option>Family Living 👨‍👩‍👧‍👦</option>
                <option>Energy Saving ⚡</option>
                <option>Accessibility ♿</option>
            </select><br><br>
            <button type="button" onclick="analyzeDemo()">Analyze (Demo)</button>
        </form>
    </div>
    
    <div class="results" id="results">
        <h2>📊 Demo Results</h2>
        <div id="demoOutput"></div>
    </div>
    
    <script>
        function analyzeDemo() {
            const fileInput = document.getElementById('fileInput');
            const mode = document.getElementById('mode').value;
            
            if (!fileInput.files[0]) {
                alert('Please select a file first!');
                return;
            }
            
            // Simulate AI analysis
            document.getElementById('demoOutput').innerHTML = `
                <h3>✅ Analysis Complete!</h3>
                <p><strong>Mode:</strong> ${mode}</p>
                <p><strong>Detected:</strong> 5 rooms (Living room, 3 bedrooms, kitchen)</p>
                <p><strong>Sustainability Score:</strong> 85/100 🌟</p>
                <p><strong>CO2 Reduction:</strong> 1,200 kg/year</p>
                <p><strong>Energy Savings:</strong> 2,500 kWh/year</p>
                <h4>Optimization Suggestions:</h4>
                <ul>
                    <li>Add south-facing windows for better daylight</li>
                    <li>Improve cross-ventilation in living areas</li>
                    <li>Use eco-friendly materials (bamboo, recycled steel)</li>
                    <li>Optimize room adjacencies for energy efficiency</li>
                </ul>
            `;
            
            document.getElementById('results').style.display = 'block';
        }
    </script>
</body>
</html>
"""

class RequestHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-type', 'text/html')
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode())
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'404 Not Found')
    
    def do_POST(self):
        if self.path == '/api/upload':
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            
            # Simulate processing
            response = {
                "success": True,
                "message": "File uploaded successfully (Demo Mode)",
                "analysis": {
                    "rooms": 5,
                    "sustainability_score": 85,
                    "optimization": "Energy efficient layout generated"
                }
            }
            
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())
        else:
            self.send_response(404)
            self.end_headers()

def run_server():
    server_address = ('', 8000)
    httpd = HTTPServer(server_address, RequestHandler)
    print("=" * 50)
    print("🏠 SmartSpaces AI - DEMO SERVER")
    print("=" * 50)
    print("Server running on: http://localhost:8000")
    print("This is a demo version for the hackathon")
    print("=" * 50)
    httpd.serve_forever()

if __name__ == '__main__':
    run_server()