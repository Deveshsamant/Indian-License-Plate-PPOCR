"""Local web app.
  /       photo mode: upload a car photo -> Indian number plate
  /live   traffic mode: video file or webcam -> multi-vehicle tracking, plate reading, speed + violations

    run:  .venv\\Scripts\\python app.py        (then open http://127.0.0.1:8000)
"""
import json
import os
import struct
import time

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from lpr_engine import PlateReader, active_device
from traffic_engine import TrafficSession, VehicleDetector

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get('LPR_MODEL_DIR', os.path.join(HERE, 'models'))
MAX_UPLOAD_MB = 20

print('Loading models from', MODEL_DIR, '...')
t0 = time.time()
reader = PlateReader(MODEL_DIR)
VEHICLE_ONNX = os.path.join(MODEL_DIR, 'PP-YOLOE-S_vehicle.onnx')
vehicles = VehicleDetector(VEHICLE_ONNX) if os.path.exists(VEHICLE_ONNX) else None
DEVICE = active_device(reader.recognizers[reader.default].sess)
print(f'Ready in {time.time() - t0:.1f}s on {DEVICE}. Recognisers: {list(reader.recognizers)}; '
      f'traffic mode: {"on" if vehicles else "off (vehicle model missing)"}')

app = FastAPI(title='Indian Number Plate Reader', docs_url='/api/docs')
app.mount('/static', StaticFiles(directory=os.path.join(HERE, 'static')), name='static')


@app.middleware('http')
async def revalidate_pages(request, call_next):
    """Browsers must check with the server before reusing a cached page/script (a cheap 304 when unchanged),
    so an updated app is never run with stale JavaScript."""
    response = await call_next(request)
    if request.url.path in ('/', '/live') or request.url.path.startswith('/static/'):
        response.headers['Cache-Control'] = 'no-cache'
    return response


@app.get('/')
def index():
    return FileResponse(os.path.join(HERE, 'static', 'index.html'))


@app.get('/live')
def live():
    return FileResponse(os.path.join(HERE, 'static', 'live.html'))


@app.get('/api/health')
def health():
    return {'status': 'ok', 'device': DEVICE, 'models': list(reader.recognizers), 'default': reader.default,
            'traffic': vehicles is not None}


@app.post('/api/read')
async def read_plate(image: UploadFile = File(...), model: str = Form(None)):
    data = await image.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f'Image larger than {MAX_UPLOAD_MB} MB')
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)   # also applies the EXIF rotation
    if img is None:
        raise HTTPException(400, 'Could not read that file as an image (use JPG, PNG, BMP or WEBP).')
    if model and model not in reader.recognizers:
        raise HTTPException(400, f'Unknown model {model!r}; choose one of {list(reader.recognizers)}')
    res = reader.read(img, model)
    return JSONResponse({
        'plate': res.plate, 'confidence': res.confidence, 'valid_format': res.valid_format, 'box': res.box,
        'texts': res.texts, 'timings_ms': res.timings_ms, 'model': model or reader.default, 'device': DEVICE,
        'image_size': [img.shape[1], img.shape[0]],
    })


@app.websocket('/ws/traffic')
async def traffic(ws: WebSocket):
    """Text messages = JSON config (speed_limit, mode, model, calibration, reset).
    Binary messages = 8-byte little-endian float64 media timestamp (seconds) + JPEG frame."""
    await ws.accept()
    if vehicles is None:
        await ws.send_json({'type': 'error', 'message': 'Vehicle model missing - run download_models.py'})
        await ws.close(); return
    sess = TrafficSession(vehicles, reader)
    try:
        while True:
            msg = await ws.receive()
            if msg['type'] == 'websocket.disconnect':
                break
            if msg.get('text'):
                sess.configure(json.loads(msg['text']))
                await ws.send_json({'type': 'config', 'calibrated': sess.speed.H is not None, 'limit': sess.limit,
                                    'mode': sess.mode, 'model': sess.model})
                continue
            data = msg.get('bytes') or b''
            if len(data) < 16:
                continue
            t = struct.unpack('<d', data[:8])[0]
            frame = cv2.imdecode(np.frombuffer(data, np.uint8, offset=8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            await ws.send_json(await run_in_threadpool(sess.process, frame, t))
    except WebSocketDisconnect:
        pass
    finally:
        sess.close()


if __name__ == '__main__':
    host, port = os.environ.get('LPR_HOST', '127.0.0.1'), int(os.environ.get('LPR_PORT', 8000))
    if os.environ.get('LPR_OPEN_BROWSER') == '1':          # start.bat sets this: open the page once the server is up
        import threading, webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f'http://{host}:{port}')).start()
    uvicorn.run(app, host=host, port=port)
