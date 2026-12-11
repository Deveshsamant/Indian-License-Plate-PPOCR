"""Download the ONNX models used by the web app (vehicle detector, text detector, fine-tuned recognisers).

    python download_models.py
"""
import os
import sys
import urllib.request
import zipfile

URL = os.environ.get('LPR_ONNX_URL',
                     'https://github.com/Deveshsamant/Indian-License-Plate-PPOCR/releases/download/v1.0/lpr_onnx_models.zip')
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, 'models')
NEEDED = ['PP-YOLOE-S_vehicle.onnx', 'PP-OCRv5_mobile_det.onnx', 'PP-OCRv5_server_rec_plate.onnx', 'PP-OCRv5_server_rec_plate.yml',
          'PP-OCRv4_server_rec_plate.onnx', 'PP-OCRv4_server_rec_plate.yml']


def main():
    if all(os.path.exists(os.path.join(DEST, f)) for f in NEEDED):
        print('Models already present in', DEST)
        return
    os.makedirs(DEST, exist_ok=True)
    zpath = os.path.join(DEST, 'lpr_onnx_models.zip')
    print('Downloading', URL)

    def progress(blocks, bsize, total):
        if total > 0:
            sys.stdout.write(f'\r  {min(100, blocks * bsize * 100 // total):3d}%'); sys.stdout.flush()
    urllib.request.urlretrieve(URL, zpath, progress)
    print()
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DEST)
    os.remove(zpath)
    missing = [f for f in NEEDED if not os.path.exists(os.path.join(DEST, f))]
    print('Done.' if not missing else f'Missing after download: {missing}')


if __name__ == '__main__':
    main()
