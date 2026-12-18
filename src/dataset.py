# -*- coding: utf-8 -*-
"""
Сборка тестового датасета: 10 PDF по 30-40 страниц из реальных документов
из открытых источников. Скачивает источники в кеш, режет на куски, склеивает,
ведёт манифест «страницы -> тип документа». Опционально перегоняет страницы
в JPEG (эмуляция сканов) — важно для проверки OCR.
"""
import hashlib
import json
import os
import random

import fitz
import requests

OUT_DIR = "dataset"
CACHE = os.path.join(OUT_DIR, "_cache")
FILES_N = 10
PAGES_MIN, PAGES_MAX = 35, 60
RASTERIZE = True          # True = перегнать страницы в JPEG (сканоподобный вид)
DPI = 150

MANIFEST = [
    # (url, doc_code, doc_name)
    # --- уставы ---
    ("https://xn--80aeqfkcsb1d.xn--p1ai/wp-content/uploads/2026/07/ustav-snt-2026-novyj.pdf",
     "USTV", "Устав СНТ Михайлово"),
    ("https://sntradist.ru/assets/media/ustav/ustav-2026.pdf",
     "USTV", "Устав СНТ Радист"),
    ("https://redansnt.ru/wp-content/uploads/2026/03/%D0%A3%D1%81%D1%82%D0%B0%D0%B2-%D0%A0%D0%B5%D0%B4%D0%B0%D0%BD-2026.pdf",
     "USTV", "Устав СНТ Редан"),
    ("https://snt-ur.ru/netcat_files/userfiles/NEW230526/Ustav_SNT_Usadba_Romanovo_redaktsiya_2_30.05.2026.pdf",
     "USTV", "Устав СНТ Усадьба Романово"),
    ("https://sntdonskoe.ru/documents/%D0%A3%D1%81%D1%82%D0%B0%D0%B2_%D0%A1%D0%9D%D0%A2_%D0%94%D0%BE%D0%BD%D1%81%D0%BA%D0%BE%D0%B5_2024_%D0%BD%D0%BE%D0%B2%D0%B0%D1%8F_%D1%80%D0%B5%D0%B4%D0%B0%D0%BA%D1%86%D0%B8%D1%8F.pdf",
     "USTV", "Устав СНТ Донское"),
    # --- оборотно-сальдовые ведомости ---
    ("https://www.snt-pobeda.ru/wp-content/uploads/2025/08/osv_2024.pdf",
     "OSVD", "ОСВ СНТ Победа"),
    ("https://polyankadsk1.ru/f/vedomost_na_01122026.pdf",
     "OSVD", "ОСВ СНТ Полянка"),
    ("http://tek-zeya.ru/raskr_info_energi/2024/11.%D0%9E%D0%B1%D0%BE%D1%80%D0%BE%D1%82%D0%BD%D0%BE-%D1%81%D0%B0%D0%BB%D1%8C%D0%B4%D0%BE%D0%B2%D0%B0%D1%8F%20%D0%B2%D0%B5%D0%B4%D0%BE%D0%BC%D0%BE%D1%81%D1%82%D1%8C%20%D0%BF%D0%BE%20%D1%81%D1%87%D0%B5%D1%82%D1%83%2026.pdf",
     "OSVD", "ОСВ ООО Энергия 5"),
    ("https://school23.gosuslugi.ru/netcat_files/34/1756/oborotno_sal_d.vedomost_za_2024g.pdf",
     "OSVD", "ОСВ школа № 23"),
    # --- бухгалтерская отчётность ---
    ("https://www.red-soft.ru/files/rs2021.pdf",
     "BALN", "Баланс Ред Софт"),
    ("https://koloshotel.ru/wp-content/uploads/2023/05/otchetnost-2020-god.pdf",
     "BALN", "Отчётность гостиницы Колос"),
    ("https://www.rosneft.ru/upload/site1/document_report/RSBU_12m_2025.pdf",
     "BALN", "РСБУ Роснефть"),
    # --- аудиторские заключения ---
    ("https://assetmng.ru/netcat_files/380/595/audit_report_2025_MSFO.pdf",
     "AUDT", "Аудиторское заключение Эссет Менеджмент"),
    ("https://www.monocrystal.ru/content/files/Audit_buh_2025.pdf",
     "AUDT", "Аудиторское заключение Монокристалл"),
    ("https://skgelios.ru/upload/iblock/682/t02h4nlw2q6q8q12kg92lxednp7y4w6l/"
     "%D0%90%D1%83%D0%B4%D0%B8%D1%82%D0%BE%D1%80%D1%81%D0%BA%D0%BE%D0%B5%20%D0%B7%D0%B0%D0%BA%D0%BB%D1%8E%D1%87%D0%B5%D0%BD%D0%B8%D0%B5_2023.pdf",
     "AUDT", "Аудиторское заключение СК Гелиос"),
    # --- инвентаризация ---
    ("https://aeko.ru/wp-content/uploads/2019/08/Obrazec-INV-1.pdf",
     "INVT", "ИНВ-1 aeko"),
    ("https://glavkniga.ru/forms/konsultation/20_02_17_INV_opis_OS_OBRAZEC.pdf",
     "INVT", "ИНВ-1 КонсультантПлюс"),
    # --- большой донор страниц: отчёт эмитента с приложениями ---
    ("https://www.acron.ru/upload/iblock/a7b/Otchet-emitenta-za-2-kvartal-2021-g.-s-prilozheniyami.pdf",
     "OTCH", "Отчёт эмитента Акрон"),
     # --- e-disclosure: подтверждённые FileLoad.ashx-ссылки ---
    # Норникель: консолидированная МСФО 2021 (сотни страниц — отличный донор)
    ("https://www.e-disclosure.ru/portal/FileLoad.ashx?Fileid=1734515",
     "MSFO", "МСФО Норникель 2021"),
    ("https://www.e-disclosure.ru/portal/FileLoad.ashx?Fileid=1734520",
     "OTCH", "Отчёт Норникель: аудированные результаты 2021"),
    # Россети: консолидированная отчётность за 2023 (донор, ~260 страниц)
    ("https://www.e-disclosure.ru/portal/FileLoad.ashx?Fileid=1828391",
     "MSFO", "МСФО Россети 2023"),
    # Годовая бухгалтерская отчетность (все формы) — РСБУ
    ("https://www.e-disclosure.ru/portal/fileload.ashx?fileid=1744240",
     "BALN", "Годовая бухотчетность (все формы) 2021"),
    ("https://www.e-disclosure.ru/portal/FileLoad.ashx?Fileid=1621142",
     "BALN", "Годовая бухотчетность (все формы) 2019"),
    ("https://www.e-disclosure.ru/portal/fileload.ashx?fileid=1743474",
     "BALN", "Годовая бухотчетность ТД Изумруд 2021"),
    ("https://www.e-disclosure.ru/portal/FileLoad.ashx?Fileid=1923339",
     "BALN", "Годовая бухотчетность ЗООПТ 2025 (ауд.)"),
    ("https://www.e-disclosure.ru/portal/FileLoad.ashx?Fileid=1789455",
     "BALN", "Годовая бухотчетность ПАО ИФО 2022"),
    # Годовые и квартальные отчёты эмитентов
    ("https://www.e-disclosure.ru/portal/FileLoad.ashx?Fileid=1792569",
     "GOOD", "Годовой отчет ПАО ИФО 2022"),
    ("https://www.e-disclosure.ru/portal/fileload.ashx?fileid=1876180",
     "GOOD", "Годовой отчет Северсталь 2024"),
    ("https://abraudurso.ru/upload/iblock/a7f/%D0%95%D0%96%D0%9E%202%20%D0%BA%D0%B2.%202021.pdf",
     "OTCH", "ЕЖО Абрау-Дюрсо 2 кв 2021 (с приложениями)"),
    ("https://files.raspadskaya.com/iblock/b65/b65a67b3e0a932079be158b9fee51607/"
     "Otchet%20emitenta_17%2004%202023_dlya%20raskrytiya.pdf",
     "OTCH", "Отчёт эмитента Распадская 2022"),
    # Аудиторские заключения и пояснения в составе пакетов
    ("https://www.e-disclosure.ru/portal/fileload.ashx?fileid=1828750",
     "BALN", "Бухотчетность Миллеровский винзавод 2023"),
    ("https://www.e-disclosure.ru/portal/fileload.ashx?fileid=1830162",
     "BALN", "Исправленная бухотчетность + ауд. заключение с оговоркой"),
    ("https://zavod-kopir.ru/upload/iblock/062/2ewrdlg47m2r142oykn9w8hrfe201xmk.pdf",
     "BALN", "Бухотчетность АО Завод Копир (ЭЦП + ауд. заключение)"),
    ("https://russianhighways.ru/upload/iblock/743/Godovoi-buch.pdf",
     "BALN", "Бухотчетность ГК Автодор"),
    ("https://elvpr.ru/upload/download/eda/pr7l3u17bker65o3d3r8e7lxqrfywlgz.pdf",
     "OTCH", "Ежеквартальный отчет ЭЛВПР (с ауд. заключением)"),
    ("https://galich.kostroma.gov.ru/upload/medialibrary/b23/"
     "g9dm1z6ltqiwvp2io9xvm8dgwla6abt6/poyasnitelnaya_duhgalterskoy_otchetnosti.pdf",
     "POYS", "Пояснительная записка ООО Галичская УК"),
]

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def load_source(url):
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, hashlib.md5(url.encode()).hexdigest() + ".raw")
    if not os.path.exists(path):
        r = requests.get(url, headers=HEADERS, timeout=90)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
    data = open(path, "rb").read()
    if data[:5] == b"%PDF-":
        doc = fitz.open(stream=data, filetype="pdf")
        return doc
    if data[:2] == b"PK":                      # zip-архив с PDF внутри
        import zipfile, io as _io
        zf = zipfile.ZipFile(_io.BytesIO(data))
        pdfs = [n for n in zf.namelist() if n.lower().endswith(".pdf")]
        if not pdfs:
            raise ValueError(f"в zip нет PDF: {url}")
        return fitz.open(stream=zf.read(pdfs[0]), filetype="pdf")
    raise ValueError(f"не PDF и не zip: {url}")


def insert_pages(out_doc, src_doc, from_p, to_p):
    """Вставляет диапазон страниц источника в сборку; при RASTERIZE — как JPEG."""
    if RASTERIZE:
        for p in range(from_p, to_p + 1):
            pix = src_doc[p].get_pixmap(matrix=fitz.Matrix(DPI / 72, DPI / 72),
                                        alpha=False)
            pg = out_doc.new_page(width=pix.width, height=pix.height)
            pg.insert_image(fitz.Rect(0, 0, pix.width, pix.height),
                            stream=pix.tobytes("jpg"))
    else:
        out_doc.insert_pdf(src_doc, from_page=from_p, to_page=to_p)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    random.seed(42)

    sources = []
    for url, code, name in MANIFEST:
        try:
            doc = load_source(url)
            sources.append({"url": url, "code": code, "name": name,
                            "doc": doc, "pages": doc.page_count})
            print(f"OK   {code:6s} {name}: {doc.page_count} стр.")
        except Exception as e:
            print(f"SKIP {code:6s} {name}: {e}")

    order = sources[:]
    random.shuffle(order)
    cursor, manifest = 0, {}

    for fi in range(1, FILES_N + 1):
        out_doc = fitz.open()
        blocks = []
        n_pages = random.randint(PAGES_MIN, PAGES_MAX)
        while out_doc.page_count < n_pages:
            s = order[cursor % len(order)]
            cursor += 1
            start = out_doc.page_count + 1
            take = min(s["pages"], n_pages - out_doc.page_count + 2)
            insert_pages(out_doc, s["doc"], 0, take - 1)
            stop = out_doc.page_count
            blocks.append({"start": start, "stop": stop,
                           "doc_type": s["code"], "source": s["url"],
                           "doc_name": s["name"]})
        name = f"dataset_{fi:02d}.pdf"
        out_doc.save(os.path.join(OUT_DIR, name), deflate=True)
        out_doc.close()
        manifest[name] = blocks
        print(f"Собран {name}: {sum(b['stop'] - b['start'] + 1 for b in blocks)} стр.")

    with open(os.path.join(OUT_DIR, "dataset_manifest.json"),
              "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("Готово. Манифест: dataset_manifest.json")


if __name__ == "__main__":
    main()
