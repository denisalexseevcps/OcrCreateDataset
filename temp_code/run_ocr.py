# -*- coding: utf-8 -*-
# OCR документов одним PaddleOCR, без YOLO.
# Вход: изображение (jpg/png/...) или PDF.
# Для PDF: постраничная обработка; страницы с текстовым слоем берутся как есть,
# сканы рендерятся в изображения и распознаются.
# Вывод: results.txt, results.json, results.pdf (searchable: картинка +
# невидимый текстовый слой), orientation_diag.txt.

import sys
import os
import time
import json

from dotenv import load_dotenv
load_dotenv()  # читает .env из текущей папки
disable_check = os.getenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK")

from difflib import SequenceMatcher
import numpy as np
import cv2
import fitz   # PyMuPDF: pip install pymupdf
from paddleocr import PaddleOCR

# ===================== КОНФИГУРАЦИЯ =====================

lang = os.getenv("OCR_LANG", "ru")
MODELS_DIR = os.getenv("OCR_DATA_DIR")
INPUT_PATH = "D:/cps/source/Our projects/ocr/input/ilovepdf_merged_merged.pdf"   # или путь к .pdf
OUTPUT_TXT = "results.txt"
OUTPUT_JSON = "results.json"
OUTPUT_PDF = "results.pdf"              # searchable PDF с текстовым слоем
OUTPUT_DIAG = "orientation_diag.txt"

FONT_PATH = "C:/Windows/Fonts/arial.ttf"   # шрифт с кириллицей для слоя PDF

# --- Параметры PDF ---
PDF_DPI = 200                  # разрешение рендера страниц скана
TEXT_LAYER_MIN_CHARS = 50      # столько осмысленных символов — текстовый слой есть, OCR не нужен

# --- Пороги каскада ориентации ---
ORIENT_SCORE_MEAN = 0.60   # средний score ниже — подозрение на поворот
ORIENT_SHORT_RATIO = 0.30  # доля строк <= 2 символов выше — тоже
ORIENT_MIN_LINES = 10      # меньше строк — сразу считаем прогон проблемным

# --- Параметры сборки текста ---
SCORE_THRESHOLD = 0.30   # отсекаем мусорные распознавания
MIN_TEXT_LEN = 2         # однобуквенные обрывки выбрасываем (кроме цифр)
ROW_TOLERANCE = 15       # строки с близким y — одна физическая строка документа

# --- Параметры дедупликации ---
DEDUP_OVERLAP = 0.55     # вмещение > 55% меньшего бокса — дублируем друг друга
DEDUP_Y_WINDOW = 40      # сравниваем только строки, близкие по вертикали

T_SCRIPT_START = time.perf_counter()


# ===================== ОЦЕНКА КАЧЕСТВА =====================

def assess(texts, scores):
    """(средний score, доля коротких строк, вердикт «подозрительно»)."""
    usable = [(t, s) for t, s in zip(texts, scores)
              if s >= SCORE_THRESHOLD and t.strip()]
    if len(usable) < ORIENT_MIN_LINES:
        return 0.0, 1.0, True
    mean_score = sum(s for _, s in usable) / len(usable)
    short_ratio = sum(1 for t, _ in usable if len(t.strip()) <= 2) / len(usable)
    return mean_score, short_ratio, (
        mean_score < ORIENT_SCORE_MEAN or short_ratio > ORIENT_SHORT_RATIO)


def overlap_ratio(a, b):
    """Доля пересечения от площади МЕНЬШЕГО бокса (вмещение)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / min(area_a, area_b)


def text_sim(t1, t2):
    """Схожесть текстов — для статистики дедупликации."""
    return SequenceMatcher(None, t1, t2).ratio()


# ===================== ИНИЦИАЛИЗАЦИЯ =====================

print("[ИНИЦ] Загружаю PaddleOCR (lang=ru, быстрый профиль)...")

ocr_fast = PaddleOCR(
    text_detection_model_name="PP-OCRv5_mobile_det",
    text_detection_model_dir=f"{MODELS_DIR}/PP-OCRv5_mobile_det",
    text_recognition_model_name="eslav_PP-OCRv5_mobile_rec",
    text_recognition_model_dir=f"{MODELS_DIR}/eslav_PP-OCRv5_mobile_rec",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False,
)
ocr_orient = None   # создаётся лениво, только если понадобится

# ===================== ПАЙПЛАЙН ОДНОГО ИЗОБРАЖЕНИЯ =====================

def ocr_image(img_bgr):
    """
    Полный OCR-пайплайн одного изображения (numpy BGR) или пути.
    Возвращает (all_lines, output_rows, angle, mean_score, short_ratio, diag).
    all_lines: [(x1, y1, x2, y2, text, score), ...]
    """
    diag = []

    # --- Прогон 1 ---
    print("[OCR] Прогон 1: полное изображение...")
    result = ocr_fast.predict(img_bgr)[0]

    texts = result["rec_texts"]
    scores = result["rec_scores"]
    boxes = result["rec_boxes"]
    angle = result.get("doc_orientation_angle", None)

    mean_score, short_ratio, suspicious = assess(texts, scores)
    print(f"[КАЧЕСТВО] Строк: {len(texts)}, средний score: {mean_score:.2f}, "
          f"коротких строк: {short_ratio:.0%}, подозрение на поворот: {suspicious}")

    diag.append(f"Прогон 1: score_mean={mean_score:.3f}, "
                f"short_ratio={short_ratio:.3f}, строк={len(texts)}, angle={angle}")

    # --- Прогон 2 при подозрении ---
    if suspicious:
        print("[КАЧЕСТВО] Подозрение на повёрнутое изображение — повторный прогон "
              "с классификатором ориентации...")
        global ocr_orient
        if ocr_orient is None:
            ocr_orient = PaddleOCR(
                text_detection_model_dir=f"{MODELS_DIR}/PP-OCRv5_mobile_det",
                text_recognition_model_dir=f"{MODELS_DIR}/PP-OCRv5_mobile_rec",
                use_doc_orientation_classify=True,
                use_doc_unwarping=False,
                use_textline_orientation=True,
                enable_mkldnn=False,
            )
        result = ocr_orient.predict(img_bgr)[0]

        texts = result["rec_texts"]
        scores = result["rec_scores"]
        boxes = result["rec_boxes"]
        angle = result.get("doc_orientation_angle", None)

        mean_score2, short_ratio2, suspicious2 = assess(texts, scores)
        diag.append(f"Прогон 2 (с классификатором): score_mean={mean_score2:.3f}, "
                    f"short_ratio={short_ratio2:.3f}, строк={len(texts)}, angle={angle}")
        if suspicious2:
            diag.append("И второй прогон низкого качества — изображение, "
                        "вероятно, не повёрнуто, а просто трудное для OCR.")
        mean_score, short_ratio = mean_score2, short_ratio2
        print(f"[КАЧЕСТВО] Повторный прогон: средний score {mean_score2:.2f}, "
              f"угол документа: {angle}")

    # --- Сбор строк ---
    all_lines = []
    for text, score, box in zip(texts, scores, boxes):
        if score < SCORE_THRESHOLD:
            continue
        text = text.strip()
        if not text:
            continue
        if len(text) < MIN_TEXT_LEN and not text.isdigit():
            continue
        x1, y1, x2, y2 = map(int, box)
        all_lines.append((x1, y1, x2, y2, text, float(score)))

    print(f"[СБОРКА] Строк после фильтра: {len(all_lines)} (было {len(texts)})")

    # --- Дедупликация ---
    count_before = len(all_lines)
    all_lines.sort(key=lambda l: l[1])   # по y — сравниваем только с соседями
    kept = []
    dup_stats = {"дубли-совпадения": 0, "замены на более полный текст": 0}

    for line in all_lines:
        x1, y1, x2, y2, text, score = line
        dup_idx = None
        for idx, (k_x1, k_y1, k_x2, k_y2, k_text, k_score) in enumerate(kept):
            if abs(k_y1 - y1) > DEDUP_Y_WINDOW:
                continue
            if overlap_ratio((x1, y1, x2, y2), (k_x1, k_y1, k_x2, k_y2)) > DEDUP_OVERLAP:
                dup_idx = idx
                break
        if dup_idx is None:
            kept.append(line)
        else:
            k = kept[dup_idx]
            if len(text) > len(k[4]) or (len(text) == len(k[4]) and score > k[5]):
                kept[dup_idx] = line
                dup_stats["замены на более полный текст"] += 1
            else:
                dup_stats["дубли-совпадения"] += 1

    all_lines = kept
    print(f"[DEDUP] Строк до дедупликации: {count_before}, после: {len(all_lines)}, "
          f"детали: {dup_stats}")

    # --- Порядок чтения ---
    all_lines.sort(key=lambda l: (l[1], l[0]))   # сверху вниз, слева направо

    output_rows = []
    current_row = []
    current_y = None

    for x1, y1, x2, y2, text, score in all_lines:
        if current_y is None or abs(y1 - current_y) <= ROW_TOLERANCE:
            current_row.append((x1, text))
            if current_y is None:
                current_y = y1
        else:
            current_row.sort(key=lambda t: t[0])
            output_rows.append(" ".join(t for _, t in current_row))
            current_row = [(x1, text)]
            current_y = y1

    if current_row:
        current_row.sort(key=lambda t: t[0])
        output_rows.append(" ".join(t for _, t in current_row))

    return all_lines, output_rows, angle, mean_score, short_ratio, diag


# ===================== SEARCHABLE PDF =====================

def add_image_page_to_pdf(out_doc, img_bgr, all_lines):
    """Добавляет страницу: оригинал как подложка + невидимый текстовый слой."""
    h, w = img_bgr.shape[:2]
    page = out_doc.new_page(width=w, height=h)

    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Не удалось закодировать изображение в PNG")
    page.insert_image(fitz.Rect(0, 0, w, h), stream=buf.tobytes())

    for x1, y1, x2, y2, text, score in sorted(all_lines, key=lambda l: (l[1], l[0])):
        box_h = max(y2 - y1, 4)
        fontsize = max(4.0, box_h * 0.75)
        baseline = fitz.Point(x1, y2 - box_h * 0.2)
        try:
            page.insert_text(
                baseline, text,
                fontsize=fontsize,
                fontname="Arial",
                fontfile=FONT_PATH,
                render_mode=3,   # 3 = невидимый текст (выделяется и ищется)
            )
        except Exception as e:
            print(f"[PDF] Пропущена строка '{text[:30]}...': {e}")


# ===================== ГЛАВНЫЙ КОНВЕЙР =====================

ext = os.path.splitext(INPUT_PATH)[1].lower()
is_pdf = (ext == ".pdf")

if not is_pdf:
    image_bgr = cv2.imread(INPUT_PATH)
    if image_bgr is None:
        print(f"[ОШИБКА] Не удалось прочитать файл: {INPUT_PATH}")
        sys.exit(1)
    pages_img = [("изображение", image_bgr)]   # одна «страница»
else:
    src_doc = fitz.open(INPUT_PATH)
    scale = PDF_DPI / 72.0
    pages_img = []
    for page in src_doc:
        direct_text = page.get_text().strip()
        if len(direct_text) > TEXT_LAYER_MIN_CHARS:
            pages_img.append((f"страница {page.number + 1} [текстовый слой]",
                              None, direct_text))
        else:
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8)
            img = img.reshape(pix.height, pix.width, pix.n)[:, :, ::-1].copy()
            pages_img.append((f"страница {page.number + 1} [скан]", img, None))

diag_notes = []
json_pages = []
out_doc = fitz.open()

print(f"[ВХОД] {INPUT_PATH}: {len(pages_img)} страниц(ы) на обработку")

for page_idx, item in enumerate(pages_img, start=1):
    label, img, direct_text = item
    t_page = time.perf_counter()
    print(f"\n===== {label} =====")

    if img is None:
        # Страница с текстовым слоем: OCR не нужен, копируем страницу как есть
        out_doc.insert_pdf(src_doc, from_page=page_idx - 1, to_page=page_idx - 1)
        page_text = direct_text
        page_lines = []
        json_pages.append({
            "page": page_idx,
            "source": "text_layer",
            "text": page_text,
            "lines": [],
        })
        print(f"[PDF] Текстовый слой ({len(page_text)} символов), OCR пропущен")
        diag_notes.append(f"[{label}] текстовый слой, OCR пропущен, "
                          f"{len(page_text)} символов")
    else:
        all_lines, output_rows, angle, mean_score, short_ratio, page_diag = \
            ocr_image(img)
        page_text = "\n".join(output_rows)
        add_image_page_to_pdf(out_doc, img, all_lines)

        json_pages.append({
            "page": page_idx,
            "source": "ocr",
            "text": page_text,  
            "orientation_angle": angle,
            "quality": {
                "score_mean": round(mean_score, 3),
                "short_ratio": round(short_ratio, 3),
            },
            "rows": output_rows,
            "lines": [
                {
                    "text": text,
                    "score": round(score, 3),
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                }
                for (x1, y1, x2, y2, text, score) in all_lines
            ],
        })
        for note in page_diag:
            diag_notes.append(f"[{label}] {note}")

    print(f"[СТРАНИЦА {page_idx}] готово за {time.perf_counter() - t_page:.1f} с")

if is_pdf:
    src_doc.close()

# ===================== ЗАПИСЬ ФОРМАТОВ =====================

total_elapsed = time.perf_counter() - T_SCRIPT_START

# --- TXT ---
with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
    f.write(f"Вход: {INPUT_PATH}\n")
    f.write(f"Страниц обработано: {len(json_pages)}\n")
    f.write(f"Общее время: {total_elapsed:.2f} с\n")
    f.write("=" * 60 + "\n")
    for page in json_pages:
        f.write(f"\n===== {page['page']}: {page['source']} =====\n")
        f.write(page.get("text", "") + "\n")

# --- JSON ---
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump({
        "input": INPUT_PATH,
        "total_elapsed_sec": round(total_elapsed, 2),
        "pages": json_pages,
    }, f, ensure_ascii=False, indent=2)

# --- searchable PDF ---
out_doc.save(OUTPUT_PDF, deflate=True)
out_doc.close()

# --- диагностика ---
with open(OUTPUT_DIAG, "w", encoding="utf-8") as f:
    f.write(f"Вход: {INPUT_PATH}\n")
    f.write(f"Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("\n".join(diag_notes) + "\n")
    f.write(f"\nОБЩЕЕ ВРЕМЯ: {total_elapsed:.2f} с\n")

print(f"\n[ГОТОВО] TXT  — {OUTPUT_TXT}")
print(f"[ГОТОВО] JSON — {OUTPUT_JSON}")
print(f"[ГОТОВО] PDF  — {OUTPUT_PDF} (с текстовым слоем)")
print(f"[ГОТОВО] Диагностика — {OUTPUT_DIAG}")
print(f"[ОБЩЕЕ ВРЕМЯ] {total_elapsed:.2f} с")
