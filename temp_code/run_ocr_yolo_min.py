import sys
import cv2
import json
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ===================== КОНФИГУРАЦИЯ =====================

IMAGE_PATH = "D:/source/github/ocr/1-1.jpg"
DETECTOR_WEIGHTS = "D:/source/github/ocr/yolo26x-text.pt"
OUTPUT_JSON = "results.json"
OUTPUT_TXT = "results.txt"

# Режим работы:
#   True  — OCR всего изображения сразу (документы, ровные чеки). YOLO не используется.
#   False — детекция YOLO + кропы (фото под углом, сложная вёрстка).
FULL_IMAGE_MODE = False

# --- Параметры YOLO-ветки (используются при FULL_IMAGE_MODE = False) ---
PAD_X_RATIO = 0.15    # расширение кропа по горизонтали
PAD_Y_RATIO = 0.08    # расширение по вертикали
PAD_MIN = 6           # минимальный отступ в пикселях
MIN_CROP_HEIGHT = 32  # ниже этой высоты кроп будет увеличен перед OCR
UPSCALE = 2           # во сколько раз увеличивать мелкие кропы
CONF_THRESHOLD = 0.35 # минимальная уверенность детекции
BATCH_SIZE = 16       # сколько кропов отдавать в OCR за один вызов
SAVE_DEBUG_CROPS = False  # True: сохранять кропы в debug_crops/ для визуальной проверки

# --- Общие параметры сборки текста ---
MIN_TEXT_LEN = 2       # отсекаем однобуквенные обрывки (кроме одиночных цифр)
SCORE_THRESHOLD = 0.30 # минимальная уверенность распознавания строки
ROW_TOLERANCE = 15     # строки с y ближе этого значения — одна физическая строка

# --- Параметры дедупликации ---
DEDUP_OVERLAP = 0.55   # вмещение > 55% меньшего бокса — дублируем друг друга
DEDUP_Y_WINDOW = 40    # сравниваем только строки, близкие по вертикали

# ===================== ИНИЦИАЛИЗАЦИЯ =====================

print("[ИНИЦ] Загружаю PaddleOCR (lang=ru)...")
ocr = PaddleOCR(
    lang="ru",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    enable_mkldnn=False,   # обход бага oneDNN на Windows CPU
    # text_recognition_model_name="PP-OCRv5_server_rec",  # включите для большей точности
)
print("[ИНИЦ] PaddleOCR готов.")

detector = None
if not FULL_IMAGE_MODE:
    print("[ИНИЦ] Загружаю детектор YOLO...")
    detector = YOLO(DETECTOR_WEIGHTS)
    print(f"[ИНИЦ] Детектор готов, классы: {list(detector.names.values())}")

# ===================== ЗАГРУЗКА ИЗОБРАЖЕНИЯ =====================

image = cv2.imread(IMAGE_PATH)
if image is None:
    print(f"[ОШИБКА] Не удалось прочитать файл: {IMAGE_PATH}")
    sys.exit(1)

h, w = image.shape[:2]
print(f"[ВХОД] Изображение: {IMAGE_PATH}, размер {w}x{h}")

# ===================== ЭТАП 1: ПОЛУЧЕНИЕ ОБЛАСТЕЙ =====================
# В обеих ветках результат собирается в одинаковый формат:
# raw_regions = [(bbox_кропа, тексты, scores, боксы_строк, смещение_x, смещение_y, upscale)]

raw_regions = []

if FULL_IMAGE_MODE:
    print("[OCR] Режим полного изображения: распознавание целиком...")
    result = ocr.predict(IMAGE_PATH)[0]
    raw_regions.append((
        (0, 0, w, h),                 # виртуальный «кроп» — всё изображение
        result["rec_texts"],
        result["rec_scores"],
        result["rec_boxes"],
        0, 0, 1,                      # смещения нулевые, апскейл = 1
    ))
    print(f"[OCR] Строк найдено: {len(result['rec_texts'])}")

else:
    print("[YOLO] Запускаю детекцию областей...")
    det_result = detector(image, verbose=False)[0]

    if det_result.obb is not None:
        print("[YOLO] Режим модели: OBB (наклонные рамки)")
        raw_boxes = [
            (tuple(map(int, obb.xyxy[0])), int(obb.cls[0]), float(obb.conf[0]))
            for obb in det_result.obb
        ]
    elif det_result.boxes is not None:
        print("[YOLO] Режим модели: обычные рамки")
        raw_boxes = [
            (tuple(map(int, b.xyxy[0])), int(b.cls[0]), float(b.conf[0]))
            for b in det_result.boxes
        ]
    else:
        print("[YOLO] Детекций нет")
        sys.exit(0)

    print(f"[YOLO] Найдено областей: {len(raw_boxes)}")

    # --- Вырезка кропов ---
    crops = []
    meta = []

    if SAVE_DEBUG_CROPS:
        import os
        os.makedirs("debug_crops", exist_ok=True)

    print("[CROP] Вырезаю области...")
    for i, (xyxy, cls_id, conf) in enumerate(raw_boxes):
        x1, y1, x2, y2 = xyxy

        if conf < CONF_THRESHOLD:
            continue

        bw, bh = x2 - x1, y2 - y1
        pad_x = max(PAD_MIN, int(bw * PAD_X_RATIO))
        pad_y = max(PAD_MIN, int(bh * PAD_Y_RATIO))

        x1_c = max(0, x1 - pad_x)
        y1_c = max(0, y1 - pad_y)
        x2_c = min(w, x2 + pad_x)
        y2_c = min(h, y2 + pad_y)

        crop = image[y1_c:y2_c, x1_c:x2_c]
        if crop.size == 0:
            continue

        ch, cw = crop.shape[:2]
        crop_upscale = 1
        if ch < MIN_CROP_HEIGHT:
            crop = cv2.resize(crop, None, fx=UPSCALE, fy=UPSCALE,
                              interpolation=cv2.INTER_CUBIC)
            crop_upscale = UPSCALE

        crops.append(crop)
        if SAVE_DEBUG_CROPS:
            cv2.imwrite(f"debug_crops/crop_{i:03d}.png", crop)
        meta.append((i, cls_id, conf, xyxy, x1_c, y1_c, crop_upscale))

    print(f"[CROP] Отобрано кропов для OCR: {len(crops)}")
    if not crops:
        print("[CROP] Ни одного кропа не прошло фильтр — снизьте CONF_THRESHOLD")
        sys.exit(0)

    # --- Пакетный OCR по кропам ---
    print(f"[OCR] Пакетное распознавание ({len(crops)} кропов, батч {BATCH_SIZE})...")

    batch_index = 0
    for start in range(0, len(crops), BATCH_SIZE):
        batch = crops[start:start + BATCH_SIZE]
        batch_meta = meta[start:start + BATCH_SIZE]
        batch_index += 1
        print(f"[OCR] Батч {batch_index} / "
              f"{(len(crops) + BATCH_SIZE - 1) // BATCH_SIZE} "
              f"(кропы {batch_meta[0][0] + 1}–{batch_meta[-1][0] + 1})...")

        batch_results = ocr.predict(batch)
        for res, (i, cls_id, conf, xyxy, cx, cy, up) in zip(batch_results, batch_meta):
            raw_regions.append((xyxy, res["rec_texts"], res["rec_scores"],
                                res["rec_boxes"], cx, cy, up))

# ===================== ЭТАП 2: СБОР ВСЕХ СТРОК В КООРДИНАТЫ ИЗОБРАЖЕНИЯ =====================

all_lines = []   # (y1, x1, x2, y2, text, score)

for _, texts, scores, boxes, crop_x1, crop_y1, up in raw_regions:
    for text, score, box in zip(texts, scores, boxes):
        if score < SCORE_THRESHOLD:
            continue
        text = text.strip()
        if not text:
            continue
        # Однобуквенные обрывки пропускаем, но одиночные цифры сохраняем
        if len(text) < MIN_TEXT_LEN and not text.isdigit():
            continue

        bx1, by1, bx2, by2 = map(int, box)
        # Координаты на исходном изображении (для полного изображения смещения = 0)
        abs_x1 = crop_x1 + bx1 // up
        abs_y1 = crop_y1 + by1 // up
        abs_x2 = crop_x1 + bx2 // up
        abs_y2 = crop_y1 + by2 // up
        all_lines.append((abs_y1, abs_x1, abs_x2, abs_y2, text, float(score)))

print(f"[СБОРКА] Строк с координатами: {len(all_lines)}")

# ===================== ЭТАП 3: ДЕДУПЛИКАЦИЯ СТРОК =====================

def overlap_ratio(a, b):
    """Доля пересечения от площади МЕНЬШЕГО бокса (вмещение).
    Короткий обрывок внутри длинной строки даёт ~1.0, а IoU — почти ноль."""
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

count_before = len(all_lines)
all_lines.sort(key=lambda l: l[0])   # по y — сравниваем с соседями
kept = []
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
        # Перекрылись: оставляем более полный текст (при равной длине — более уверенный)
        k = kept[dup_idx]
        if len(text) > len(k[4]) or (len(text) == len(k[4]) and score > k[5]):
            kept[dup_idx] = line

all_lines = kept
print(f"[DEDUP] Строк до дедупликации: {count_before}, после: {len(all_lines)}")

# ===================== ЭТАП 4: СБОРКА ТЕКСТА В ПОРЯДКЕ ЧТЕНИЯ =====================

output_rows = []
current_row = []
current_y = None

for y, x1, x2, y2, text, score in all_lines:
    if current_y is None or abs(y - current_y) <= ROW_TOLERANCE:
        current_row.append((x1, text))
        current_y = y if current_y is None else current_y
    else:
        current_row.sort(key=lambda t: t[0])
        output_rows.append("  ".join(t for _, t in current_row))
        current_row = [(x1, text)]
        current_y = y

if current_row:
    current_row.sort(key=lambda t: t[0])
    output_rows.append("  ".join(t for _, t in current_row))

# ===================== ЭТАП 5: ЗАПИСЬ В TXT =====================

with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
    f.write(f"Изображение: {IMAGE_PATH}\n")
    f.write(f"Всего строк текста: {len(output_rows)}\n")
    f.write("=" * 60 + "\n\n")
    for row in output_rows:
        f.write(row + "\n")

print(f"[ГОТОВО] Текст сохранён в {OUTPUT_TXT} ({len(output_rows)} строк)")