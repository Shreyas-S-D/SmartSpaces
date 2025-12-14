# run.py - MINIMAL WORKING VERSION
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import uvicorn

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return HTMLResponse("""
    <!DOCTYPE html>
    <html>
    <head>
        <title>SmartSpaces AI</title>
        <style>
            body { font-family: Arial; padding: 40px; text-align: center; }
            h1 { color: #667eea; }
            .box { background: #f5f5f5; padding: 30px; border-radius: 10px; margin: 20px auto; max-width: 500px; }
        </style>
    </head>
    <body>
        <h1>🏠 SmartSpaces AI</h1>
        <div class="box">
            <h2>✅ Server is Running!</h2>
            <p>Upload endpoint: POST /api/upload</p>
            <p>Test endpoint: GET /api/test</p>
        </div>
    </body>
    </html>
    """)

@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    return {"message": "File received", "filename": file.filename}

@app.get("/api/test")
def test():
    return {"status": "ok", "message": "Server is working!"}

if __name__ == "__main__":
    print("🚀 Starting SmartSpaces AI Server...")
    print("📡 Open: http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8001, reload=True)  # Port 8001 instead