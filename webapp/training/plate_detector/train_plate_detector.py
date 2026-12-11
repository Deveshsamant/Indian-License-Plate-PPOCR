"""Train a YOLO11 number-plate DETECTOR for Indian plates on a Kaggle GPU (T4 x2).

Data (all attached as Kaggle datasets, licences in brackets):
  * saisirishan/indian-vehicle-dataset            our recogniser's dataset (CC BY-NC-ND 4.0) - its 338 validation
                                                  images are EXCLUDED so the end-to-end test stays unseen
  * deepakat002/indian-vehicle-number-plate-yolo-annotation   Indian traffic-camera frames, small plates (CC0)
  * kedarsai/indian-license-plates-with-labels                Indian plates (CC0)
  * paneraghanshyam/gujarat-vehicle-number-plates-yolo-ready  Gujarat plates (Apache-2.0)
  * andrewmvd/car-plate-detection                             mixed-country plates (CC0)

Every label format found is converted to one YOLO class "plate". Output in /kaggle/working:
  plate_det.onnx (640x640, raw YOLO head, NMS done by the app), best.pt, metrics.json, training curves.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3,<9', 'onnx', 'onnxslim'], check=True)

import torch                                 # noqa: E402
from PIL import Image                        # noqa: E402
from ultralytics import YOLO                 # noqa: E402

IN, OUT = '/kaggle/input', '/kaggle/working'
DS = os.path.join(OUT, 'plates')
IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
PLATE_WORDS = ('plate', 'licen', 'number', 'lp', 'np', 'anpr')
VAL_FRACTION = 0.15

# validation images of the recogniser's split (dataset_manifest.json of release v1.0) - never trained on
VAL_IMAGES = set([
    'State-wise_OLX/AN/AN1.jpg',
    'State-wise_OLX/AN/AN10.jpg',
    'State-wise_OLX/AN/AN2.jpg',
    'State-wise_OLX/AP/AP1.jpg',
    'State-wise_OLX/AP/AP21.jpg',
    'State-wise_OLX/AP/AP25.jpg',
    'State-wise_OLX/AP/AP29.jpg',
    'State-wise_OLX/AP/AP45.jpg',
    'State-wise_OLX/AP/AP46.jpg',
    'State-wise_OLX/AP/AP5.jpg',
    'State-wise_OLX/AR/AR13.jpg',
    'State-wise_OLX/AR/AR2.jpg',
    'State-wise_OLX/AR/AR4.jpg',
    'State-wise_OLX/AS/AS11.jpg',
    'State-wise_OLX/AS/AS16.jpg',
    'State-wise_OLX/AS/AS19.jpg',
    'State-wise_OLX/AS/AS2.jpg',
    'State-wise_OLX/AS/AS21.jpg',
    'State-wise_OLX/AS/AS25.jpg',
    'State-wise_OLX/AS/AS7.jpg',
    'State-wise_OLX/BR/BR11.jpg',
    'State-wise_OLX/BR/BR12.jpg',
    'State-wise_OLX/BR/BR14.jpg',
    'State-wise_OLX/BR/BR18.jpg',
    'State-wise_OLX/BR/BR4.jpg',
    'State-wise_OLX/BR/BR6.jpg',
    'State-wise_OLX/CG/CG1.jpg',
    'State-wise_OLX/CG/CG12.jpg',
    'State-wise_OLX/CG/CG14.jpg',
    'State-wise_OLX/CG/CG17.jpg',
    'State-wise_OLX/CG/CG6.jpg',
    'State-wise_OLX/CG/CG9.jpg',
    'State-wise_OLX/CH/CH6.jpg',
    'State-wise_OLX/DL/DL19.jpg',
    'State-wise_OLX/DL/DL2.jpg',
    'State-wise_OLX/DL/DL21.jpg',
    'State-wise_OLX/DL/DL22.jpg',
    'State-wise_OLX/DL/DL25.jpg',
    'State-wise_OLX/DL/DL28.jpg',
    'State-wise_OLX/DL/DL33.jpg',
    'State-wise_OLX/DL/DL5.jpg',
    'State-wise_OLX/DN/DN7.jpg',
    'State-wise_OLX/GA/GA1.jpg',
    'State-wise_OLX/GJ/GJ12.jpg',
    'State-wise_OLX/GJ/GJ13.jpg',
    'State-wise_OLX/GJ/GJ22.jpg',
    'State-wise_OLX/GJ/GJ24.jpg',
    'State-wise_OLX/GJ/GJ25.jpg',
    'State-wise_OLX/GJ/GJ28.jpg',
    'State-wise_OLX/GJ/GJ6.jpg',
    'State-wise_OLX/GJ/GJ9.jpg',
    'State-wise_OLX/HP/HP14.jpg',
    'State-wise_OLX/HP/HP17.jpg',
    'State-wise_OLX/HP/HP5.jpg',
    'State-wise_OLX/HP/HP7.jpg',
    'State-wise_OLX/HP/HP9.jpg',
    'State-wise_OLX/HR/HR13.jpg',
    'State-wise_OLX/HR/HR17.jpg',
    'State-wise_OLX/HR/HR22.jpg',
    'State-wise_OLX/HR/HR4.jpg',
    'State-wise_OLX/HR/HR5.jpg',
    'State-wise_OLX/JH/JH1.jpg',
    'State-wise_OLX/JH/JH10.jpg',
    'State-wise_OLX/JH/JH2.jpg',
    'State-wise_OLX/JK/JK14.jpg',
    'State-wise_OLX/JK/JK17.jpg',
    'State-wise_OLX/JK/JK22.jpg',
    'State-wise_OLX/JK/JK28.jpg',
    'State-wise_OLX/JK/JK30.jpg',
    'State-wise_OLX/JK/JK32.jpg',
    'State-wise_OLX/JK/JK5.jpg',
    'State-wise_OLX/JK/JK7.jpg',
    'State-wise_OLX/KA/KA1.jpg',
    'State-wise_OLX/KA/KA10.jpg',
    'State-wise_OLX/KA/KA11.jpg',
    'State-wise_OLX/KA/KA18.jpg',
    'State-wise_OLX/KA/KA19.jpg',
    'State-wise_OLX/KA/KA7.jpg',
    'State-wise_OLX/KL/KL16.jpg',
    'State-wise_OLX/MH/MH14.jpg',
    'State-wise_OLX/MH/MH19.jpg',
    'State-wise_OLX/MH/MH20.jpg',
    'State-wise_OLX/MH/MH21.jpg',
    'State-wise_OLX/MH/MH3.jpg',
    'State-wise_OLX/MH/MH8.jpg',
    'State-wise_OLX/ML/ML10.jpg',
    'State-wise_OLX/ML/ML11.jpg',
    'State-wise_OLX/ML/ML22.jpg',
    'State-wise_OLX/ML/ML33.jpg',
    'State-wise_OLX/ML/ML36.jpg',
    'State-wise_OLX/ML/ML38.jpg',
    'State-wise_OLX/ML/ML39.jpg',
    'State-wise_OLX/ML/ML7.jpg',
    'State-wise_OLX/MN/MN2.jpg',
    'State-wise_OLX/MP/MP6.jpg',
    'State-wise_OLX/MP/MP7.jpg',
    'State-wise_OLX/NL/NL3.jpg',
    'State-wise_OLX/NL/NL5.jpg',
    'State-wise_OLX/NL/NL9.jpg',
    'State-wise_OLX/OD/OD10.jpg',
    'State-wise_OLX/OD/OD11.jpg',
    'State-wise_OLX/OD/OD15.jpg',
    'State-wise_OLX/OD/OD16.jpg',
    'State-wise_OLX/OD/OD17.jpg',
    'State-wise_OLX/OD/OD20.jpg',
    'State-wise_OLX/OD/OD23.jpg',
    'State-wise_OLX/OD/OD26.jpg',
    'State-wise_OLX/PB/PB10.jpg',
    'State-wise_OLX/PB/PB18.jpg',
    'State-wise_OLX/PB/PB20.jpg',
    'State-wise_OLX/PB/PB21.jpg',
    'State-wise_OLX/PB/PB25.jpg',
    'State-wise_OLX/PB/PB26.jpg',
    'State-wise_OLX/PB/PB29.jpg',
    'State-wise_OLX/PB/PB9.jpg',
    'State-wise_OLX/PY/PY6.jpg',
    'State-wise_OLX/RJ/RJ10.jpg',
    'State-wise_OLX/RJ/RJ5.jpg',
    'State-wise_OLX/RJ/RJ9.jpg',
    'State-wise_OLX/SK/SK10.jpg',
    'State-wise_OLX/SK/SK11.jpg',
    'State-wise_OLX/SK/SK12.jpg',
    'State-wise_OLX/SK/SK2.jpg',
    'State-wise_OLX/SK/SK7.jpg',
    'State-wise_OLX/TN/TN10.jpg',
    'State-wise_OLX/TN/TN4.jpg',
    'State-wise_OLX/TR/TR1.jpg',
    'State-wise_OLX/TR/TR2.jpg',
    'State-wise_OLX/TR/TR4.jpg',
    'State-wise_OLX/TS/TS16.jpg',
    'State-wise_OLX/TS/TS6.jpg',
    'State-wise_OLX/UK/UK1.jpg',
    'State-wise_OLX/UK/UK6.jpg',
    'State-wise_OLX/UK/UK7.jpg',
    'State-wise_OLX/UK/UK8.jpg',
    'State-wise_OLX/UP/UP19.jpg',
    'State-wise_OLX/UP/UP2.jpg',
    'State-wise_OLX/UP/UP21.jpg',
    'State-wise_OLX/UP/UP27.jpg',
    'State-wise_OLX/UP/UP28.jpg',
    'State-wise_OLX/UP/UP5.jpg',
    'State-wise_OLX/WB/WB13.jpg',
    'State-wise_OLX/WB/WB15.jpg',
    'State-wise_OLX/WB/WB2.jpg',
    'State-wise_OLX/WB/WB23.jpg',
    'State-wise_OLX/WB/WB27.jpg',
    'State-wise_OLX/WB/WB3.jpg',
    'State-wise_OLX/WB/WB5.jpg',
    'State-wise_OLX/WB/WB8.jpg',
    'State-wise_OLX/WB/WB9.jpg',
    'google_images/0a720df9-e4ef-4e44-8c13-b39b9be8444d___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_Nissan-Terrano-6.jpg',
    'google_images/18d2b870-7817-46da-a59a-6406c1b472c9___1033.png',
    'google_images/1a0da3dc-6667-4092-bc2a-a541a06f1e90___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_Nissan-Terrano9.jpg',
    'google_images/20dd73fd-9e05-4bdc-b380-d8148b194ae7___Maruti-Swift-Number-Plates-Design.jpg.jpeg',
    'google_images/21cc678a-b9c5-4bbb-ace0-9e096e799632___unnamed-300x225.jpg - Copy.jpeg',
    'google_images/304b14b8-dc3c-41cb-94b6-635864e2e964___number-plate-protector-car-safeplate-250x250.jpg.jpeg',
    'google_images/346a6946-ae0a-4b3f-b094-d971124b2064___banner_3.png',
    'google_images/351a22eb-bf0a-44d6-8b6d-5ffca753c261___bike-number-plate-500x500.jpg.jpeg',
    'google_images/3f677265-d5fa-439f-be23-feaacce22c49___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_848126147_2_1080x720_nissan-terrano-xl-d-plus-2014-diesel-upload-photos.jpg',
    'google_images/3fd93f90-f778-4f14-8b0f-67dd0be88a06___561644d1308248087-beware-fake-registration-numbers-imported-cars-proof-pg-3-257491_10150223034216705_685851704_7325894_6 - Copy.jpeg',
    'google_images/3fd93f90-f778-4f14-8b0f-67dd0be88a06___561644d1308248087-beware-fake-registration-numbers-imported-cars-proof-pg-3-257491_10150223034216705_685851704_7325894_6829197_o.jpg.jpeg',
    'google_images/4eb236a3-6547-4103-b46f-3756d21128a9___06-Sanjay-Dutt.jpg.jpeg',
    'google_images/4ed4509a-18ed-44cd-bfe3-b1cce982e365___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_Nissan-Terrano-3.jpg',
    'google_images/4f86fbad-3a04-4c11-a8fa-e897727fc2c7___Number-plate-1.jpg.jpeg',
    'google_images/5231116f-7a07-4ce2-b437-d34b497e7969___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_844329566_3_1080x720_nissan-terrano-xe-d-2014-diesel-.jpg',
    'google_images/52b45060-9645-47c7-882d-b69a5bf07eff___1006372d1351343820-my-new-maruti-swift-zxi-21102012241.jpg.jpeg',
    'google_images/5747d3e8-4dd0-435f-942d-34b84f03344c___Maruti-Suzuki-Swift-Number-Plates-Design.jpg.jpeg',
    'google_images/57e92915-935a-4a91-91f8-f3ad70040a6e___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_847071203_1_1080x720_nissan-terrano-xv-d-thp-premium-110-ps-2015-diesel-ghaziabad.jpg',
    'google_images/5ac9f7b9-f7cc-4161-bbd1-7f377bb890bf___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_Nissan-Terrano-John-Abraham.jpg',
    'google_images/5b49ae32-c799-45e3-b139-9c56acf6370d___2014-Volkswagen-Polo-Review.jpg.jpeg',
    'google_images/5cbd7465-ad12-4e6b-8eaf-d7056c3852f8___New-2018-Maruti-Suzuki-Swift-radiator-grille-600x398.jpg.jpeg',
    'google_images/6578ae52-8431-4854-ba24-756888891756___1496414894_2017-maruti-suzuki-ciaz.jpg.jpeg',
    'google_images/6bf2730d-82bf-43ac-8802-b61315d85b96___2017-Skoda-Octavia-rear-high-revealed-for-India-images.jpg.jpeg',
    'google_images/6cd15e75-3e26-41f2-a6aa-b1b58dec1c48___volkswagen-polo-exquisite-limited-edition-m1_720x540.jpg.jpeg',
    'google_images/7073bd18-c0bf-47da-9e43-8c9d27831f11___new_Skoda-Laura-rear.jpg.jpeg',
    'google_images/760ba77a-8992-4574-8cba-6c081d9e3e19___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_04f4c639c871fba0b4cc6475604e40b7_large.jpg',
    'google_images/7616cb19-df24-4d29-b679-5252391a547f___Skoda-Laura-rear.jpg.jpeg',
    'google_images/8625b831-13a1-4b7d-9466-826cd6d36c67___1304650d1414861991-number-plates-merchandise-canvas-ink-gurgaon-edit-closed-10471269_1537317779842156_5063668061078329632_n.jpg.jpeg',
    'google_images/868b996f-1f40-47ca-8222-b0f2750d7010___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_nissan-terrano-left-side-view.jpg',
    'google_images/88294212-f11c-46a7-a91a-04c9da19efa6___DSC_8221-L.jpg.jpeg',
    'google_images/8e0b8c6f-850f-4918-983a-7fa110368d32___banner_4.png',
    'google_images/931dfd5a-3d1f-4a08-9234-0453545e27ea___1297127d1412798792-maruti-ciaz-official-review-imag0627.jpg.jpeg',
    'google_images/936623d4-b47c-4da7-ab2e-6ac3cc63f861___new_216279d1481352986-silver-venom-mahindra-scorpio-s4-2016-ownership-review-wp_20161122_11_19_00_pro.jpg.jpeg',
    'google_images/9cd75347-8952-40b1-97c5-d628f1b59590___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_Maruti-Swift-Number-Plates-Design.jpg',
    'google_images/a285cdf6-4640-41ee-b3f3-b721f334466f___Skoda-Octavia-RS-launched-in-India-3.jpg.jpeg',
    'google_images/a970d6e0-5948-4412-a1ec-67c5240722a8___images-gallery-misc4-250x250.jpg.jpeg',
    'google_images/af608b5e-07d6-4bcf-84d0-f0cba9e54e12___Skoda-Superb-Rear-Profile.jpg.jpeg',
    'google_images/b176b317-68a9-4c38-ac39-55e5244c9b9c___60653.jpg.jpeg',
    'google_images/b78259be-7ef5-4499-b9a2-2b8a37660e8b___Maruti-Suzuki-Celerio-Front-Number-Plates-Design.jpg.jpeg',
    'google_images/bb210ab4-795c-4b2b-9b6e-4597cbc67375___White-2BPlate.jpeg',
    'google_images/bcdc8b42-5dd4-48e2-8104-706440524bfe___hqdefault0.jpg.jpeg',
    'google_images/bdad5f66-70ad-4241-9a62-bba1123c3486___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_1447945d1449508546t-my-nissan-terrano-85-ps-_img_000000_000000.jpg',
    'google_images/bff789cd-2d58-4399-a55e-33be55f313e3___IMG_0472.jpg.jpeg',
    'google_images/c02b3989-8334-4cf7-b69c-bcd177e209d4___mqdefault.jpg.jpeg',
    'google_images/c06d4d42-591f-429e-92b4-20e701f89c14___2014-VW-Polo-facelift-spied-India-rear.jpg.jpeg',
    'google_images/c2feb2b7-fbb3-4e1e-ad48-cc8112a1ab3f___Maruti_R3_On_Test.jpg.jpeg',
    'google_images/c8a79e91-8c48-42d0-9b80-137fd033493c___automakers-number-plates-nitin-gadkari_827x510_61522653557.jpg.jpeg',
    'google_images/car-wbs-DL7CN5617_00000.png',
    'google_images/car-wbs-GJ05JH2501_00000.jpg',
    'google_images/car-wbs-GJ05JH2501_00001.jpg',
    'google_images/car-wbs-HR11F7575_00000.jpg',
    'google_images/car-wbs-HR26AZ5927_00000.png',
    'google_images/car-wbs-HR26BA8008_00000.jpeg',
    'google_images/car-wbs-HR26BU0380_00000.png',
    'google_images/car-wbs-HR26DA2330_00000.jpeg',
    'google_images/car-wbs-HRDK0830_00000.jpeg',
    'google_images/car-wbs-KA031351_00000.jpeg',
    'google_images/car-wbs-KA04MN3622_00000.jpg',
    'google_images/car-wbs-KA51MJ8156_00000.png',
    'google_images/car-wbs-KL10AV6342_00000.jpeg',
    'google_images/car-wbs-KL10AV6342_00001.jpg',
    'google_images/car-wbs-KL10AW2814_00000.jpeg',
    'google_images/car-wbs-KL10AW2814_00001.jpeg',
    'google_images/car-wbs-MH01AR5274_00000.jpeg',
    'google_images/car-wbs-MH01AV8866_00000.png',
    'google_images/car-wbs-MH02CB4545_00000.jpeg',
    'google_images/car-wbs-MH03CB6467_00000.jpg',
    'google_images/car-wbs-MH14EH7958_00000.jpeg',
    'google_images/car-wbs-MH14EH7958_00001.jpeg',
    'google_images/car-wbs-MH20CS4946_00000.jpeg',
    'google_images/car-wbs-MH20EE7598_00000.jpeg',
    'google_images/car-wbs-MH20EE7598_00001.jpeg',
    'google_images/car-wbs-MH20EJ0364_00000.png',
    'google_images/car-wbs-RJ02CC0784_00000.jpg',
    'google_images/car-wbs-TN19S4523_00000.png',
    'google_images/car-wbs-TN21AT0480_00000.jpg',
    'google_images/car-wbs-TN21AT0480_00001.jpg',
    'google_images/car-wbs-TN21BY0166_00000.png',
    'google_images/car-wbs-TN38BW1139_00000.jpeg',
    'google_images/car-wbs-TN58AM1_00000.jpeg',
    'google_images/car-wbs-TN74AL5074_00000.jpeg',
    'google_images/car-wbs-TN99F2378_00000.jpeg',
    'google_images/car-wbs-TS08ER1643_00000.png',
    'google_images/car-wbs-UP16CT2233_00000.jpg',
    'google_images/car-wbs-UP32FH2653_00000.jpg',
    'google_images/car-wbs-WB74X7605_00000.jpeg',
    'google_images/cbd81ff4-fc2a-4cd5-bed6-0fef4c456caa___226616d1495986750-zoomcar-review-mahindra-scorpio-s4-09-pamban.jpg.jpeg',
    'google_images/cf011553-f802-4b11-99ec-6e03d731b646___new_2014-VW-Polo-facelift-spied-India-rear.jpg.jpeg',
    'google_images/d1115e64-987f-4a72-b9bb-853f67ca37b6___new_2014-Volkswagen-Polo-Review.jpg.jpeg',
    'google_images/dfebb432-82cd-4154-b919-0d8be2c0d85a___5e4697c6f639f3f341b2feb170d72795af3fc998.jpg.jpeg',
    'google_images/e204c50d-b861-4f68-827f-575351d150b4___Maruti-Baleno-RS-4.jpg.jpeg',
    'google_images/e4907f73-1fbc-412c-a766-9c81bb31449c___2016-Chevrolet-TrailBlazer-India-Test-Drive-Review-e1442832290349.jpg.jpeg',
    'google_images/e77e5db3-2bc6-4223-a258-2334256be65e___new_205356-maruti-swift-torque-blue-vdi-ddis-glistening-rockstar-enters-home-img_7531.jpg.jpeg',
    'google_images/e82fc408-a209-4221-9f6d-742b4b9d4c70___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_848803268_2_1080x720_nissan-terrano-xl-d-plus-2014-diesel-upload-photos.jpg',
    'google_images/ec4bde57-11dd-4d59-96ae-b5d3b28afda5___Maruti-Suzuki-Celerio-Back-Number-Plates-Design.jpg.jpeg',
    'google_images/f16274c4-0d3d-4c85-9dcc-5ac71734b281___speedex-number-plates-nandanam-chennai-car-number-plate-dealers-1ofla74.jpg.jpeg',
    'google_images/f265077a-611f-4a18-abe5-46518b1756e6___1232700-take-look-number-plate-uploadfromtaptalk1398055489406.jpg.jpeg',
    'google_images/f59d42f8-dc55-4b60-bb91-c2db3644f2ff___841309873_1_1080x720_mahindra-scorpio-vlx-airbags-bs-iii-2012-diesel-.jpg.jpeg',
    'google_images/f94e9bcf-ec4a-418a-8685-14b71b82a039___3e7fd381-0ae5-4421-8a70-279ee0ec1c61_848126147_1_1080x720_nissan-terrano-xl-d-plus-2014-diesel-surat.jpg',
    'video_images/car-wbs-MH03AR5549_00000.jpg',
    'video_images/car-wbs-MH43BU2401_00000.png',
    'video_images/car-wbs-MH46BV0688_00000.png',
    'video_images/car-ybs-MH46AD5258_00000.png',
    'video_images/car-ybs-MH46AD5258_00001.png',
    'video_images/video10_1200.jpg',
    'video_images/video10_1210.jpg',
    'video_images/video10_1220.jpg',
    'video_images/video10_1230.jpg',
    'video_images/video10_1240.jpg',
    'video_images/video10_1250.jpg',
    'video_images/video10_1260.jpg',
    'video_images/video10_1270.jpg',
    'video_images/video10_1280.jpg',
    'video_images/video10_1290.jpg',
    'video_images/video10_1420.jpg',
    'video_images/video10_760.jpg',
    'video_images/video10_770.jpg',
    'video_images/video10_850.jpg',
    'video_images/video10_860.jpg',
    'video_images/video10_870.jpg',
    'video_images/video10_880.jpg',
    'video_images/video10_890.jpg',
    'video_images/video10_900.jpg',
    'video_images/video10_910.jpg',
    'video_images/video10_920.jpg',
    'video_images/video10_930.jpg',
    'video_images/video10_940.jpg',
    'video_images/video10_950.jpg',
    'video_images/video10_960.jpg',
    'video_images/video10_970.jpg',
    'video_images/video10_980.jpg',
    'video_images/video10_990.jpg',
    'video_images/video11_1300.jpg',
    'video_images/video11_1320.jpg',
    'video_images/video11_1440.jpg',
    'video_images/video11_2380.jpg',
    'video_images/video11_2550.jpg',
    'video_images/video11_2560.jpg',
    'video_images/video11_2570.jpg',
    'video_images/video11_3680.jpg',
    'video_images/video11_3690.jpg',
    'video_images/video11_3710.jpg',
    'video_images/video11_3750.jpg',
    'video_images/video11_4010.jpg',
    'video_images/video11_4020.jpg',
    'video_images/video11_4030.jpg',
    'video_images/video11_4390.jpg',
    'video_images/video11_4410.jpg',
    'video_images/video11_4420.jpg',
    'video_images/video11_4430.jpg',
    'video_images/video11_4440.jpg',
    'video_images/video11_4450.jpg',
    'video_images/video11_4460.jpg',
    'video_images/video11_4470.jpg',
    'video_images/video2_1360.jpg',
    'video_images/video2_610.jpg',
    'video_images/video2_620.jpg',
    'video_images/video2_650.jpg',
    'video_images/video4_1100.jpg',
    'video_images/video4_2370.jpg',
    'video_images/video4_2380.jpg',
    'video_images/video4_2390.jpg',
    'video_images/video4_2410.jpg',
    'video_images/video4_2420.jpg',
    'video_images/video4_2430.jpg',
    'video_images/video4_2440.jpg',
    'video_images/video4_2970.jpg',
    'video_images/video4_330.jpg',
    'video_images/video4_340.jpg',
    'video_images/video4_3500.jpg',
    'video_images/video4_3510.jpg',
    'video_images/video4_3520.jpg',
    'video_images/video4_3720.jpg',
    'video_images/video8_0.jpg',
    'video_images/video8_10.jpg',
    'video_images/video8_1680.jpg',
    'video_images/video8_20.jpg',
    'video_images/video8_2460.jpg',
    'video_images/video8_250.jpg',
    'video_images/video8_260.jpg',
    'video_images/video8_270.jpg',
    'video_images/video8_780.jpg',
    'video_images/video8_790.jpg',
    'video_images/video8_800.jpg',
    'video_images/video8_950.jpg',
    'video_images/video8_960.jpg',
    'video_images/video8_970.jpg',
    'video_images/video8_980.jpg',
])

t_start = time.time()
print('GPUs:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])


def h(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def is_plate_name(name, single):
    n = (name or '').lower()
    return single or any(w in n for w in PLATE_WORDS)


def voc_boxes(xml_path):
    root = ET.parse(xml_path).getroot()
    objs = root.findall('object')
    names = {o.findtext('name') for o in objs}
    single = len(names) == 1
    size = root.find('size')
    wh = (int(float(size.findtext('width'))), int(float(size.findtext('height')))) if size is not None and size.findtext('width') else None
    out = []
    for o in objs:
        if not is_plate_name(o.findtext('name'), single):
            continue
        b = o.find('bndbox')
        if b is None:
            continue
        out.append([float(b.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')])
    return out, wh, names


def yolo_lines(txt_path, keep_classes):
    lines = []
    for ln in open(txt_path, encoding='utf-8', errors='ignore'):
        p = ln.split()
        if len(p) < 5:
            continue
        try:
            c = int(float(p[0])); x, y, w, hh = map(float, p[1:5])
        except ValueError:
            continue
        if keep_classes is not None and c not in keep_classes:
            continue
        if w > 0 and hh > 0:
            lines.append(f'0 {x:.6f} {y:.6f} {w:.6f} {hh:.6f}')
    return lines


def class_filter(img_path, root):
    """YOLO class ids that mean 'plate', from a classes.txt / data.yaml near the image (None = keep all)."""
    d = os.path.dirname(img_path)
    while d.startswith(root):
        for f in ('classes.txt', 'data.yaml'):
            p = os.path.join(d, f)
            if os.path.exists(p):
                txt = open(p, encoding='utf-8', errors='ignore').read()
                if f == 'classes.txt':
                    names = [x.strip() for x in txt.splitlines() if x.strip()]
                else:
                    import yaml
                    y = yaml.safe_load(txt) or {}
                    names = y.get('names', [])
                    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else names
                if not names:
                    return None
                keep = {i for i, n in enumerate(names) if is_plate_name(n, len(names) == 1)}
                return keep or None
        d = os.path.dirname(d)
    return None


def find_label(img):
    stem, d = os.path.splitext(os.path.basename(img))[0], os.path.dirname(img)
    cands_txt = [os.path.join(d, stem + '.txt'),
                 os.path.join(d.replace('/images', '/labels'), stem + '.txt'),
                 os.path.join(os.path.dirname(d), 'labels', stem + '.txt')]
    cands_xml = [os.path.join(d, stem + '.xml'),
                 os.path.join(d.replace('/images', '/annotations'), stem + '.xml'),
                 os.path.join(os.path.dirname(d), 'annotations', stem + '.xml'),
                 os.path.join(d.replace('/images', '/labels'), stem + '.xml')]
    for p in cands_txt:
        if p != img and os.path.exists(p):
            return 'yolo', p
    for p in cands_xml:
        if os.path.exists(p):
            return 'voc', p
    return None, None


# ------------------------------------------------------------------ build one YOLO dataset
for split in ('train', 'val'):
    os.makedirs(os.path.join(DS, 'images', split), exist_ok=True)
    os.makedirs(os.path.join(DS, 'labels', split), exist_ok=True)

def list_sources():
    """Attached datasets: /kaggle/input/<slug> or /kaggle/input/datasets/<owner>/<slug> (newer mounts)."""
    out = []
    for d in sorted(glob.glob(os.path.join(IN, '*'))):
        if os.path.basename(d) in ('datasets', 'competitions', 'models', 'notebooks'):
            out += sorted(p for p in glob.glob(os.path.join(d, '*', '*')) if os.path.isdir(p))
        elif os.path.isdir(d):
            out.append(d)
    return out


sources = list_sources()
print('sources:', sources, flush=True)
stats = {}
for src in sources:
    name = os.path.basename(src.rstrip('/'))
    imgs = [p for p in glob.glob(os.path.join(src, '**', '*'), recursive=True) if p.lower().endswith(IMG_EXT)]
    n_lab = n_box = 0
    fmt_count = {}
    keep_cache = {}
    for img in sorted(imgs):
        fmt, lab = find_label(img)
        if fmt is None:
            continue
        rel = os.path.relpath(img, src).replace(os.sep, '/')
        if fmt == 'yolo':
            dkey = os.path.dirname(img)
            if dkey not in keep_cache:
                keep_cache[dkey] = class_filter(img, src)
            lines = yolo_lines(lab, keep_cache[dkey])
        else:
            boxes, wh, _ = voc_boxes(lab)
            if not boxes:
                continue
            if wh is None or wh[0] <= 0:
                try:
                    wh = Image.open(img).size
                except Exception:
                    continue
            W, H = wh
            lines = []
            for x1, y1, x2, y2 in boxes:
                x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2)); y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
                if x2 - x1 >= 2 and y2 - y1 >= 2:
                    lines.append(f'0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}')
        if not lines:
            continue
        # split: the recogniser's val images stay out; video frames are split by video (no near-duplicates)
        sub = rel.split('/')
        is_sai = any(s in rel for s in ('State-wise_OLX/', 'google_images/', 'video_images/'))
        key_rel = '/'.join(sub[sub.index(next(s for s in sub if s in ('State-wise_OLX', 'google_images', 'video_images'))):]) if is_sai else rel
        if is_sai:
            split = 'val' if key_rel in VAL_IMAGES else 'train'
        else:
            group = sub[0] if (len(sub) > 1 and sub[0].lower().startswith('vid')) else rel
            split = 'val' if h(name + group) < VAL_FRACTION else 'train'
        uid = f'{name[:20]}_{hashlib.md5(rel.encode()).hexdigest()[:10]}'
        ext = os.path.splitext(img)[1].lower()
        dst = os.path.join(DS, 'images', split, uid + ext)
        if not os.path.exists(dst):
            os.symlink(img, dst)
        with open(os.path.join(DS, 'labels', split, uid + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + '\n')
        n_lab += 1; n_box += len(lines); fmt_count[fmt] = fmt_count.get(fmt, 0) + 1
    stats[name] = {'images_found': len(imgs), 'labelled': n_lab, 'plates': n_box, 'formats': fmt_count}
    print(f'{name:60s} images {len(imgs):6d}  labelled {n_lab:6d}  plates {n_box:6d}  {fmt_count}', flush=True)

n_train = len(os.listdir(os.path.join(DS, 'images', 'train'))); n_val = len(os.listdir(os.path.join(DS, 'images', 'val')))
print(f'TOTAL train {n_train}  val {n_val}', flush=True)
assert n_train > 200 and n_val > 50, 'too little data found - check the attached datasets'
data_yaml = os.path.join(DS, 'data.yaml')
with open(data_yaml, 'w') as f:
    f.write(f'path: {DS}\ntrain: images/train\nval: images/val\nnames:\n  0: plate\n')

# ------------------------------------------------------------------ train
ngpu = torch.cuda.device_count()
device = ','.join(str(i) for i in range(ngpu)) if ngpu > 1 else 0
model = YOLO('yolo11s.pt')                    # COCO-pretrained start
model.train(data=data_yaml, imgsz=640, epochs=120, patience=30, batch=32, device=device, workers=4,
            project=os.path.join(OUT, 'runs'), name='plate', exist_ok=True, seed=0, cos_lr=True,
            fliplr=0.0,                       # mirrored plates do not exist
            degrees=4.0, scale=0.6, translate=0.15, mosaic=1.0, close_mosaic=15, plots=True, time=4.0)

# ------------------------------------------------------------------ evaluate + export
best_pt = os.path.join(OUT, 'runs', 'plate', 'weights', 'best.pt')
best = YOLO(best_pt)
m = best.val(data=data_yaml, imgsz=640, device=0, split='val', plots=True, project=os.path.join(OUT, 'runs'), name='plate_val', exist_ok=True)
metrics = {'mAP50': float(m.box.map50), 'mAP50_95': float(m.box.map), 'precision': float(m.box.mp), 'recall': float(m.box.mr),
           'train_images': n_train, 'val_images': n_val, 'sources': stats, 'minutes': round((time.time() - t_start) / 60, 1)}
print(json.dumps(metrics, indent=1))
json.dump(metrics, open(os.path.join(OUT, 'metrics.json'), 'w'), indent=1)
onnx_path = best.export(format='onnx', imgsz=640, opset=17, simplify=True, dynamic=False)
shutil.copy(onnx_path, os.path.join(OUT, 'plate_det.onnx'))
shutil.copy(best_pt, os.path.join(OUT, 'plate_det_best.pt'))
for f in ('results.png', 'results.csv', 'BoxPR_curve.png', 'confusion_matrix.png', 'val_batch0_pred.jpg'):
    p = os.path.join(OUT, 'runs', 'plate', f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(OUT, 'plate_' + f))
shutil.rmtree(DS, ignore_errors=True)        # symlinks/labels only; keeps the output small
print('done in', round((time.time() - t_start) / 60, 1), 'min')
