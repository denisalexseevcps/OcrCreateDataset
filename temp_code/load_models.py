
# -*- coding: utf-8 -*-
# Загрузка ВСЕХ моделей и словарей PaddleOCR для офлайн-работы (ru + en).

import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["PADDLE_PDX_MODEL_SOURCE"] = "BOS"   # Baidu Object Storage — доступен из РФ

from paddleocr import PaddleOCR

TEST_IMAGE = "D:/source/github/ocr/1-1.jpg"

MODELS = [
    # --- Русский ---
    ("RU: базовый mobile (ваш скрипт)", dict(
        lang="ru",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )),
    ("RU: классификатор ориентации (прогон 2 каскада)", dict(
        lang="ru",
        use_doc_orientation_classify=True,
        use_doc_unwarping=False,
        use_textline_orientation=True,
        enable_mkldnn=False,
    )),
    ("RU: server rec (точное распознавание)", dict(
        lang="ru",
        text_recognition_model_name="PP-OCRv5_server_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )),
    ("RU: server det + server rec", dict(
        text_detection_model_name="PP-OCRv5_server_det",
        text_recognition_model_name="PP-OCRv5_server_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )),

    # --- Английский ---
    ("EN: базовый mobile", dict(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )),
    ("EN: server rec", dict(
        lang="en",
        text_recognition_model_name="PP-OCRv5_server_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )),

    # --- Резерв: восточнославянская mobile ---
    ("Резерв: eslav mobile rec", dict(
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="eslav_PP-OCRv5_mobile_rec",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )),
]

for name, kwargs in MODELS:
    print(f"\n=== Загружаю: {name} ===")
    engine = PaddleOCR(**kwargs)
    engine.predict(TEST_IMAGE)   # прогон гарантирует инициализацию всех модулей
    print(f"=== Готово: {name} ===")

print("\n[ГОТОВО] Модели и словари скачаны в кэш:")
print(r"  C:\Users\<пользователь>\.paddlex\official_models")