# OCR документов одним PaddleOCR, без YOLO.
# Пайплайн: OCR всего изображения -> каскад ориентации -> сбор строк ->
# дедупликация -> порядок чтения -> TXT.
# Плюс: таймирование каждого этапа и общее время работы.

import sys
import os
import time

from dotenv import load_dotenv
load_dotenv()  # читает .env из текущей папки
disable_check = os.getenv("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK")

from difflib import SequenceMatcher
from paddleocr import PaddleOCR

# ===================== КОНФИГУРАЦИЯ =====================

lang = os.getenv("OCR_LANG", "ru")
MODELS_DIR = os.getenv("OCR_DATA_DIR")

IMAGE_PATH = "D:/cps/source/Our projects/ocr/input/i.webp"
OUTPUT_TXT = "results.txt"
OUTPUT_DIAG = "orientation_diag.txt"
OUTPUT_TIMING = "timing.txt"            # лог времени выполнения этапов
OUTPUT_VIS_DIR = "debug_vis"
# MODELS_DIR = "D:/source/github/ocr/models"
OUTPUT_PDF = "results.pdf"      # searchable PDF: картинка + невидимый текстовый слой
OUTPUT_JSON = "results.json"
FONT_PATH = "C:/Windows/Fonts/arial.ttf"   # шрифт с кириллицей для текстового сло

# --- Пороги каскада ориентации ---
ORIENT_SCORE_MEAN = 0.60
ORIENT_SHORT_RATIO = 0.30
ORIENT_MIN_LINES = 10

# --- Параметры сборки текста ---
SCORE_THRESHOLD = 0.30
MIN_TEXT_LEN = 2
ROW_TOLERANCE = 15

# --- Параметры дедупликации ---
DEDUP_OVERLAP = 0.55
DEDUP_Y_WINDOW = 40

# ===================== ТАЙМИРОВАНИЕ =====================

T_SCRIPT_START = time.perf_counter()
_timing_notes = []          # строки лога времени
_stage_start = T_SCRIPT_START

def stage(label):
    """Завершает предыдущий этап и начинает новый.
    Печатает время прошлого этапа и копит запись для лога."""
    global _stage_start
    now = time.perf_counter()
    dur = now - _stage_start
    line = f"{label}: {dur:.2f} с"
    print(f"[ВРЕМЯ] {line}")
    _timing_notes.append(line)
    _stage_start = now

# ===================== ОЦЕНКА КАЧЕСТВА =====================

def assess(texts, scores):
    usable = [(t, s) for t, s in zip(texts, scores)
              if s >= SCORE_THRESHOLD and t.strip()]
    if len(usable) < ORIENT_MIN_LINES:
        return 0.0, 1.0, True
    mean_score = sum(s for _, s in usable) / len(usable)
    short_ratio = sum(1 for t, _ in usable if len(t.strip()) <= 2) / len(usable)
    return mean_score, short_ratio, (
        mean_score < ORIENT_SCORE_MEAN or short_ratio > ORIENT_SHORT_RATIO)


def overlap_ratio(a, b):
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
    return SequenceMatcher(None, t1, t2).ratio()


# ===================== ЭТАП 0: ИНИЦИАЛИЗАЦИЯ =====================

print("[ИНИЦ] Загружаю PaddleOCR (быстрый профиль)...")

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
ocr_orient = None

stage("Инициализация (загрузка моделей)")

# ===================== ЭТАП 1: OCR ПРОГОН 1 =====================

print("[OCR] Прогон 1: полное изображение...")
result = ocr_fast.predict(IMAGE_PATH)[0]

texts = result["rec_texts"]
scores = result["rec_scores"]
boxes = result["rec_boxes"]
angle = result.get("doc_orientation_angle", None)

os.makedirs(OUTPUT_VIS_DIR, exist_ok=True)
result.save_to_img(save_path=f"{OUTPUT_VIS_DIR}/pass1")

mean_score, short_ratio, suspicious = assess(texts, scores)
print(f"[КАЧЕСТВО] Строк: {len(texts)}, средний score: {mean_score:.2f}, "
      f"коротких строк: {short_ratio:.0%}, подозрение на поворот: {suspicious}")

diag_notes = [f"Прогон 1: score_mean={mean_score:.3f}, "
              f"short_ratio={short_ratio:.3f}, строк={len(texts)}, "
              f"angle={angle}"]

stage(f"OCR прогон 1 ({len(texts)} строк)")

# ===================== ЭТАП 2: ПРОГОН 2 ПРИ ПОДОЗРЕНИИ =====================

if suspicious:
    print("[КАЧЕСТВО] Подозрение на повёрнутое изображение — повторный прогон "
          "с классификатором ориентации...")
    if ocr_orient is None:
        ocr_orient = PaddleOCR(
            text_detection_model_dir=f"{MODELS_DIR}/PP-OCRv5_mobile_det",
            text_recognition_model_dir=f"{MODELS_DIR}/PP-OCRv5_mobile_rec",
            # doc_orientation_classify_model_dir=f"{MODELS_DIR}/PP-LCNet_x1_0_doc_ori",
            # textline_orientation_model_dir=f"{MODELS_DIR}/PP-LCNet_x0_25_textline_ori",
            use_doc_orientation_classify=True,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            enable_mkldnn=False,
        )
    stage("Инициализация второго профиля (с классификатором)")

    result = ocr_orient.predict(IMAGE_PATH)[0]

    texts = result["rec_texts"]
    scores = result["rec_scores"]
    boxes = result["rec_boxes"]
    angle = result.get("doc_orientation_angle", None)

    mean_score2, short_ratio2, suspicious2 = assess(texts, scores)
    diag_notes.append(f"Прогон 2 (с классификатором): score_mean={mean_score2:.3f}, "
                      f"short_ratio={short_ratio2:.3f}, строк={len(texts)}, "
                      f"angle={angle}")
    if suspicious2:
        diag_notes.append("И второй прогон низкого качества — изображение, "
                          "вероятно, не повёрнуто, а просто трудное для OCR.")
    print(f"[КАЧЕСТВО] Повторный прогон: средний score {mean_score2:.2f}, "
          f"угол документа: {angle}")

    stage(f"OCR прогон 2 с классификатором ({len(texts)} строк)")
else:
    diag_notes.append("Прогон 2 не потребовался.")

# ===================== ЭТАП 3: СБОР СТРОК =====================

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
    all_lines.append((y1, x1, x2, y2, text, float(score)))

print(f"[СБОРКА] Строк после фильтра: {len(all_lines)} (было {len(texts)})")

stage(f"Сбор строк ({len(all_lines)} из {len(texts)})")

# ===================== ЭТАП 4: ДЕДУПЛИКАЦИЯ =====================

count_before = len(all_lines)
all_lines.sort(key=lambda l: l[0])
kept = []
dup_stats = {"дубли-совпадения": 0, "замены на более полный текст": 0}

for line in all_lines:
    y1, x1, x2, y2, text, score = line
    dup_idx = None
    for idx, (k_y1, k_x1, k_x2, k_y2, k_text, k_score) in enumerate(kept):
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

stage(f"Дедупликация ({count_before} -> {len(all_lines)})")

# ===================== ЭТАП 5: ПОРЯДОК ЧТЕНИЯ =====================

all_lines.sort(key=lambda l: (l[0], l[1]))

output_rows = []
current_row = []
current_y = None

for y1, x1, x2, y2, text, score in all_lines:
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

stage(f"Сборка порядка чтения ({len(output_rows)} строк)")

# ===================== ЭТАП 6: ЗАПИСЬ =====================

total_elapsed = time.perf_counter() - T_SCRIPT_START

with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
    f.write(f"Изображение: {IMAGE_PATH}\n")
    f.write(f"Всего строк текста: {len(output_rows)}\n")
    if angle is not None:
        f.write(f"Ориентация документа: {angle}\n")
    f.write("=" * 60 + "\n\n")
    f.write("\n".join(output_rows) + "\n")

with open(OUTPUT_DIAG, "w", encoding="utf-8") as f:
    f.write("\n".join(diag_notes) + "\n")

with open(OUTPUT_TIMING, "w", encoding="utf-8") as f:
    f.write(f"Тайминг обработки: {IMAGE_PATH}\n")
    f.write(f"Дата: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("-" * 40 + "\n")
    f.write("\n".join(_timing_notes) + "\n")
    f.write("-" * 40 + "\n")
    f.write(f"ОБЩЕЕ ВРЕМЯ: {total_elapsed:.2f} с\n")

print(f"[ГОТОВО] Текст сохранён в {OUTPUT_TXT} ({len(output_rows)} строк)")
print(f"[ГОТОВО] Диагностика качества — в {OUTPUT_DIAG}")
print(f"[ГОТОВО] Тайминг — в {OUTPUT_TIMING}")
print(f"[ОБЩЕЕ ВРЕМЯ] {total_elapsed:.2f} с")
