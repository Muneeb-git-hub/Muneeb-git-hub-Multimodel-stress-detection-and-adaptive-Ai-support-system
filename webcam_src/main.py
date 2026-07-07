# ============================================================
# main.py — FastAPI stress detection server
# Run with: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
# ============================================================
import threading
import time
from fastapi import FastAPI
from fastapi.responses import (HTMLResponse,
                                StreamingResponse,
                                JSONResponse)
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from inference import StressDetector

app = FastAPI(
    title       = 'Stress Detector API',
    description = 'Real-time stress detection from webcam',
    version     = '1.0.0'
)

app.mount('/static',
          StaticFiles(directory='static'),
          name='static')

templates = Jinja2Templates(directory='templates')

# global detector
detector = StressDetector(
    model_path  = 'models/resnet_savedmodel',
    config_path = 'models/config.json'
)


def start_webcam():
    detector.start_webcam()


webcam_thread = threading.Thread(
    target = start_webcam,
    daemon = True
)
webcam_thread.start()
time.sleep(2)


@app.get('/', response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(
        'index.html', {'request': request})


@app.get('/video_feed')
async def video_feed():
    def frame_generator():
        while True:
            jpeg = detector.get_jpeg()
            if jpeg is None:
                time.sleep(0.03)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n'
                   + jpeg + b'\r\n')
            time.sleep(0.033)

    return StreamingResponse(
        frame_generator(),
        media_type='multipart/x-mixed-replace;'
                   'boundary=frame'
    )


@app.get('/stress_data')
async def stress_data():
    return JSONResponse(detector.get_state())


@app.get('/reset')
async def reset_calibration():
    detector.scorer.reset_calibration()
    return JSONResponse(
        {'status': 'calibration reset'})


@app.get('/health')
async def health():
    return JSONResponse({
        'status'     : 'running',
        'frame_count': detector.frame_count,
        'webcam'     : detector.running
    })