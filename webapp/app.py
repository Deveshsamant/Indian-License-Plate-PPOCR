"""Local web app: upload a car photo -> get the Indian number plate.

    run:  .venv\\Scripts\\python app.py        (then open http://127.0.0.1:8000)
"""
import os
import time

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from lpr_engine import PlateReader, active_device

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get('LPR_MODEL_DIR', os.path.join(HERE, 'models'))
MAX_UPLOAD_MB = 20

print('Loading models from', MODEL_DIR, '...')
t0 = time.time()
reader = PlateReader(MODEL_DIR)
DEVICE = active_device(reader.recognizers[reader.default].sess)
print(f'Ready in {time.time() - t0:.1f}s on {DEVICE}. Recognisers: {list(reader.recognizers)}')

app = FastAPI(title='Indian Number Plate Reader', docs_url='/api/docs')
app.mount('/static', StaticFiles(directory=os.path.join(HERE, 'static')), name='static')


@app.get('/')
def index():
    return FileResponse(os.path.join(HERE, 'static', 'index.html'))


@app.get('/api/health')
def health():
    return {'status': 'ok', 'device': DEVICE, 'models': list(reader.recognizers), 'default': reader.default}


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


if __name__ == '__main__':
    host, port = os.environ.get('LPR_HOST', '127.0.0.1'), int(os.environ.get('LPR_PORT', 8000))
    if os.environ.get('LPR_OPEN_BROWSER') == '1':          # start.bat sets this: open the page once the server is up
        import threading, webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f'http://{host}:{port}')).start()
    uvicorn.run(app, host=host, port=port)
