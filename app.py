"""
CV Asistanı — İlana göre yapay zeka önerili CV editörü
-----------------------------------------------------
Akış:
  1) Giriş ekranı: CV (PDF / PNG / JPG) yüklenir.
     - İsteğe bağlı olarak başvurulacak ilanın URL'i (veya metni) girilir.
  2) Editör: CV'nin metin katmanı + OCR ile okunan (resme gömülü) yazılar
     düzenlenebilir kutulara dönüşür, tasarım (arka plan) aynen korunur.
     OCR: sütun/rozet ayrımı, koyu zemindeki açık yazılar için ayrı okuma, düşük güvenli
     kelimelerde İngilizce modelle ikinci okuma; eski yazılar inpainting ile silinir.
     GEMINI_API_KEY varsa OCR metinleri sayfa görüntüsüne bakan Gemini ile düzeltilir.
  3) İlan verildiyse Gemini (ücretsiz katman) CV'yi ilana göre okur ve
     değişiklik önerileri üretir. Kullanıcı her öneriyi onaylar / düzenler /
     reddeder; onaylananlar CV'ye işlenir.
  4) "PDF indir" ile aynı tasarımda, en fazla 1 MB'lık PDF üretilir.

Ortam değişkenleri:
  GEMINI_API_KEY   Google AI Studio'dan alınan ücretsiz anahtar (zorunlu, analiz için)
  GEMINI_MODEL     Varsayılan: gemini-flash-latest
  DATA_DIR         Yüklenen dosyaların tutulduğu klasör (varsayılan ./data)
  OCR_LANG         Tesseract dili (varsayılan tur; İngilizce satırlar da okunur)
  TESSDATA_BEST    "best" Tesseract modellerinin klasörü (Docker'da /opt/tessdata; boş = kapalı)
  MAX_PDF_BYTES    İndirilen PDF için üst sınır (varsayılan 1 MB)
"""

import glob
import io
import base64
import json
import math
import os
import re
import shutil
import statistics
import time
import uuid

import pymupdf
import requests
from bs4 import BeautifulSoup
from flask import Flask, Response, abort, jsonify, request, send_file

try:
    import cv2
    import numpy as np
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = shutil.which("tesseract") is not None
except Exception:  # pragma: no cover
    OCR_AVAILABLE = False

# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest").strip()
GEMINI_FALLBACKS = ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
OCR_LANG = os.environ.get("OCR_LANG", "tur")
MAX_PDF_BYTES = int(os.environ.get("MAX_PDF_BYTES", str(1024 * 1024)))
RENDER_ZOOM = 2.0          # arka plan görsellerinin çözünürlüğü
DOC_TTL_SECONDS = 24 * 3600  # yüklenen CV'ler 24 saat sonra silinir
BOLD_STROKE_RATIO = 0.086    # OCR: çizgi kalınlığı / yazı boyu bu oranı geçerse kalın sayılır

os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


# ---------------------------------------------------------------------------
# Yazı tipleri: tüm CV tek bir aileyle yazılır (orijinale en yakın olan)
# ---------------------------------------------------------------------------
def _find_font(*names):
    for name in names:
        hits = glob.glob(f"/usr/share/fonts/**/{name}", recursive=True)
        if hits:
            return hits[0]
    return None


FONTS = {
    "sans": {
        "regular": _find_font("LiberationSans-Regular.ttf", "DejaVuSans.ttf"),
        "bold": _find_font("LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"),
    },
    "serif": {
        "regular": _find_font("LiberationSerif-Regular.ttf", "DejaVuSerif.ttf"),
        "bold": _find_font("LiberationSerif-Bold.ttf", "DejaVuSerif-Bold.ttf"),
    },
}
SERIF_HINTS = ("times", "serif", "georgia", "garamond", "cambria", "minion", "merriweather",
               "playfair", "palatino", "book", "baskerville", "caslon")


def pick_family(font_names):
    """Belgede en çok kullanılan fonta bakıp sans / serif seçer."""
    if not font_names:
        return "sans"
    dominant = max(set(font_names), key=font_names.count).lower()
    if "sans" in dominant:
        return "sans"
    return "serif" if any(h in dominant for h in SERIF_HINTS) else "sans"


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def doc_dir(doc_id):
    if not re.fullmatch(r"[a-f0-9]{32}", doc_id or ""):
        abort(404)
    path = os.path.join(DATA_DIR, doc_id)
    if not os.path.isdir(path):
        abort(404)
    return path


def cleanup_old_docs():
    now = time.time()
    for path in glob.glob(os.path.join(DATA_DIR, "*")):
        try:
            if os.path.isdir(path) and now - os.path.getmtime(path) > DOC_TTL_SECONDS:
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass


def int_to_rgb(value):
    return ((value >> 16) & 255) / 255, ((value >> 8) & 255) / 255, (value & 255) / 255


def rgb_to_hex(rgb):
    return "#%02x%02x%02x" % tuple(max(0, min(255, round(c * 255))) for c in rgb)


def hex_to_rgb(value):
    value = (value or "#000000").lstrip("#")
    if len(value) != 6:
        return (0, 0, 0)
    return tuple(int(value[i:i + 2], 16) / 255 for i in (0, 2, 4))


def overlaps(a, b, ratio=0.3):
    """a dikdörtgeninin en az 'ratio' kadarı b ile kesişiyor mu?"""
    ra, rb = pymupdf.Rect(a), pymupdf.Rect(b)
    inter = ra & rb
    if inter.is_empty or ra.is_empty:
        return False
    return inter.get_area() / max(ra.get_area(), 1e-6) >= ratio


# ---------------------------------------------------------------------------
# PDF'den düzenlenebilir blok çıkarma
# ---------------------------------------------------------------------------
def extract_text_blocks(page, page_no, font_names):
    """Metin katmanındaki blokları paragraf bazında çıkarır.
    Aynı blokta stil (boyut / kalınlık) değişirse yeni blok başlatılır."""
    blocks = []
    data = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
    for b_index, block in enumerate(data["blocks"]):
        if block.get("type") != 0:
            continue
        groups, current = [], None
        for line in block["lines"]:
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            main = max(spans, key=lambda s: len(s["text"].strip()))
            size = round(main["size"], 1)
            bold = bool(main["flags"] & 16) or "bold" in main["font"].lower()
            text = "".join(s["text"] for s in line["spans"]).rstrip()
            for s in spans:
                font_names.append(s["font"])
            if current and abs(current["size"] - size) <= 0.6 and current["bold"] == bold \
                    and line["bbox"][1] - current["lines"][-1]["bbox"][3] < size * 1.2:
                current["lines"].append({"bbox": line["bbox"], "text": text, "origin": main["origin"]})
            else:
                current = {"size": size, "bold": bold, "color": main["color"],
                           "lines": [{"bbox": line["bbox"], "text": text, "origin": main["origin"]}]}
                groups.append(current)

        for g_index, g in enumerate(groups):
            rect = pymupdf.Rect()
            for ln in g["lines"]:
                rect |= pymupdf.Rect(ln["bbox"])
            # Satırları birleştir: sağ kenara dayanan satır "kaydırma"dır → boşlukla birleşir,
            # erken biten satır ise gerçek satır sonudur → \n
            text = g["lines"][0]["text"].strip()
            for prev, ln in zip(g["lines"], g["lines"][1:]):
                wrapped = prev["bbox"][2] > rect.x1 - max(g["size"] * 3, rect.width * 0.12)
                if wrapped and text.endswith("-") and not text.endswith(" -"):
                    text = text[:-1] + ln["text"].strip()
                else:
                    text += (" " if wrapped else "\n") + ln["text"].strip()
            if len(g["lines"]) > 1:
                gaps = [b["origin"][1] - a["origin"][1] for a, b in zip(g["lines"], g["lines"][1:])]
                lh = max(1.0, min(2.2, statistics.median(gaps) / g["size"]))
            else:
                lh = 1.2
            blocks.append({
                "id": f"p{page_no}b{b_index}g{g_index}",
                "page": page_no, "source": "pdf",
                "x": rect.x0, "y": rect.y0, "w": rect.width, "h": rect.height,
                "text": text, "size": g["size"], "bold": g["bold"],
                "color": rgb_to_hex(int_to_rgb(g["color"])), "lineheight": round(lh, 2),
                "align": "left", "bg": None,
            })
    return blocks


BULLETS = {"*", "¢", "»*", "»", "«", "•", "·", "°", "*»", "+", "e", "©", "®", "o", "-", "–"}
EN_STOPWORDS = {"the", "and", "of", "to", "in", "with", "for", "a", "an", "on", "as", "i", "my", "is",
                "am", "have", "has", "at", "by", "from", "experience", "skills", "education"}
TR_CHARS = set("çğışöüÇĞŞÖÜ")


def _tess_config(psm):
    cfg = f"--oem 1 --psm {psm}"
    best = os.environ.get("TESSDATA_BEST", "/opt/tessdata")
    if os.path.exists(os.path.join(best, OCR_LANG.split("+")[0] + ".traineddata")) and \
            os.path.getsize(os.path.join(best, OCR_LANG.split("+")[0] + ".traineddata")) > 1_000_000:
        cfg += f" --tessdata-dir {best}"
    return cfg


def _tess_words(gray, psm, ox, oy, tag, inverted=False):
    """Tesseract kelimeleri (filtrelenmemiş); koordinatlar tüm sayfa görüntüsüne göre (piksel)."""
    try:
        data = pytesseract.image_to_data(Image.fromarray(gray), lang=OCR_LANG, config=_tess_config(psm),
                                         output_type=pytesseract.Output.DICT)
    except Exception:
        return []
    words = []
    for i, text in enumerate(data["text"]):
        text = (text or "").strip()
        try:
            conf = float(data["conf"][i])
        except ValueError:
            conf = -1
        if not text or conf < 0:
            continue
        x0, y0 = ox + data["left"][i], oy + data["top"][i]
        words.append({"x0": x0, "y0": y0, "x1": x0 + data["width"][i], "y1": y0 + data["height"][i],
                      "text": text, "conf": conf, "inv": inverted,
                      "key": (tag, data["block_num"][i], data["par_num"][i], data["line_num"][i])})
    return words


def _second_opinion(words, gray):
    """Düşük güvenli kelimeleri İngilizce modelle tek kelime olarak yeniden okur; hangisi daha
    eminse onu kullanır (ör. 'EXPERİENCE' → 'EXPERIENCE')."""
    if "eng" in OCR_LANG.split("+"):
        return
    H, W = gray.shape
    weak = sorted((w for w in words if w["conf"] < 60 and sum(c.isalnum() for c in w["text"]) >= 3),
                  key=lambda w: w["conf"])[:40]
    for w in weak:
        pad = max(4, (w["y1"] - w["y0"]) // 3)
        crop = gray[max(0, w["y0"] - pad):min(H, w["y1"] + pad), max(0, w["x0"] - pad):min(W, w["x1"] + pad)]
        if crop.size == 0:
            continue
        if w["inv"]:
            crop = 255 - crop
        try:
            data = pytesseract.image_to_data(Image.fromarray(crop), lang="eng", config="--oem 1 --psm 7",
                                             output_type=pytesseract.Output.DICT)
        except Exception:
            return
        found = [(data["text"][i].strip(), float(data["conf"][i])) for i in range(len(data["text"]))
                 if data["text"][i].strip()]
        if len(found) == 1 and found[0][1] > w["conf"] + 10 and \
                abs(len(found[0][0]) - len(w["text"])) <= 2:
            w["text"], w["conf"] = found[0]


PUNCT = {"—", "–", "-", "&", "/", "+", "|"}


def _keep_word(w):
    """Fotoğraf / ikon kaynaklı çöp kelimeleri eler, sık OCR hatalarını düzeltir."""
    text, conf = w["text"], w["conf"]
    if text in ("|", "l|", "|l"):
        w["text"] = text = "I"  # Tesseract büyük I harfini sık sık | okur
    alnum = sum(ch.isalnum() for ch in text)
    if text in BULLETS and not text.isalnum():
        return conf >= 20
    if text in PUNCT:
        return conf >= 40
    if alnum == 0:
        return False
    min_conf = 15 if alnum >= 6 else 30 if alnum >= 4 else 45
    return conf >= min_conf and not (len(text) <= 2 and conf < 70 and text not in ("I", "a", "&"))


def _dark_regions(gray, zoom):
    """Koyu zeminli alanlar (rozet/pill, koyu başlık bandı vb.): burada yazı açık renktir."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(5, int(3 * zoom) | 1)
    bg = cv2.medianBlur(small, k)
    mask = (bg < 115).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    out = []
    min_h = 6 * zoom / 4  # en az ~6 pt yükseklik
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h >= min_h and w >= min_h * 1.5 and area > 0.4 * w * h:
            comp = (labels[y:y + h, x:x + w] == i).astype(np.uint8)
            # İçindeki yazı deliklerini doldur: dış konturu tamamen boya
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            comp = np.zeros_like(comp)
            cv2.drawContours(comp, contours, -1, 1, thickness=cv2.FILLED)
            out.append(((x * 4, y * 4, (x + w) * 4, (y + h) * 4), comp))
    return out


def ocr_words(page, existing):
    """Sayfadaki resim alanlarını okur. Dönüş: (kelimeler [pt], RGB render, zoom)."""
    regions = []
    for info in page.get_image_info():
        r = pymupdf.Rect(info["bbox"]) & page.rect
        if r.width > 40 and r.height > 12:
            regions.append(r)
    if not regions:
        return [], None, 1
    zoom = min(4.0, math.sqrt(36e6 / max(1.0, page.rect.width * page.rect.height)))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    words = []
    for r_index, region in enumerate(regions):
        x0, y0 = int(region.x0 * zoom), int(region.y0 * zoom)
        x1, y1 = int(region.x1 * zoom), int(region.y1 * zoom)
        crop = gray[y0:y1, x0:x1]
        normal = _tess_words(crop, 11, x0, y0, f"r{r_index}")
        # Koyu zeminli alanları ayrıca ters çevirip oku (beyaz yazı)
        dark_words, dark_boxes = [], []
        for d_index, ((dx0, dy0, dx1, dy1), comp) in enumerate(_dark_regions(crop, zoom)):
            sub = crop[dy0:dy1, dx0:dx1].copy()
            # Bölgenin dışında kalan köşeleri (ör. yuvarlak rozet köşeleri) zemin rengiyle doldur
            inside_mask = cv2.resize(comp, (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_NEAREST)
            inside_mask = cv2.erode(inside_mask, np.ones((3, 3), np.uint8), iterations=int(zoom))
            if inside_mask.any():
                sub[inside_mask == 0] = int(np.median(sub[inside_mask > 0]))
            sub = cv2.normalize(255 - sub, None, 0, 255, cv2.NORM_MINMAX)
            pad = int(4 * zoom)
            sub = cv2.copyMakeBorder(sub, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            psm = 7 if (dy1 - dy0) < 2.2 * 14 * zoom else 6
            found = _tess_words(sub, psm, x0 + dx0 - pad, y0 + dy0 - pad, f"r{r_index}d{d_index}", True)
            for w in found:
                w["badge"] = (x0 + dx0, y0 + dy0, x0 + dx1, y0 + dy1, inside_mask)
            if found:
                dark_words += found
                dark_boxes.append((x0 + dx0, y0 + dy0, x0 + dx1, y0 + dy1))

        def inside(w):
            cx, cy = (w["x0"] + w["x1"]) / 2, (w["y0"] + w["y1"]) / 2
            return any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in dark_boxes)
        words += [w for w in normal if not inside(w)] + dark_words
    _second_opinion(words, gray)
    words = [w for w in words if _keep_word(w)]

    # piksel → pt, metin katmanıyla çakışanları at
    result = []
    for w in words:
        rect = pymupdf.Rect(w["x0"] / zoom, w["y0"] / zoom, w["x1"] / zoom, w["y1"] / zoom)
        if any(overlaps(rect, (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])) for b in existing):
            continue
        w["px"] = (w["x0"], w["y0"], w["x1"], w["y1"])
        w["rect"] = rect
        w["h"] = rect.height
        result.append(w)
    return result, rgb, zoom


def _segments(words, font):
    """Tesseract satırlarını büyük boşluklardan böler (sütunlar, yan yana rozetler)."""
    lines = {}
    for w in words:
        lines.setdefault(w["key"], []).append(w)
    segs = []
    for ws in lines.values():
        ws.sort(key=lambda w: w["rect"].x0)
        h = statistics.median(w["h"] for w in ws)
        cur = [ws[0]]
        in_badge = "d" in str(ws[0]["key"][0])  # koyu zeminli rozet: tek parça kalsın
        for w in ws[1:]:
            if not in_badge and w["rect"].x0 - cur[-1]["rect"].x1 > max(1.3 * h, 4):
                segs.append(cur)
                cur = [w]
            else:
                cur.append(w)
        segs.append(cur)
    out = []
    for s in segs:
        rect = pymupdf.Rect()
        for w in s:
            rect |= w["rect"]
        text = " ".join(w["text"] for w in s)
        tl = font.text_length(text, 1.0)
        out.append({"words": s, "rect": rect, "h": statistics.median(w["h"] for w in s), "text": text,
                    # genişlikten yazı boyu tahmini: aynı paragrafın satırlarında hemen hemen sabittir
                    "sw": rect.width / tl if len(text) >= 4 and tl > 0 else None})
    return out


def _fix_line(text):
    words = text.split(" ")
    if len(words) > 1 and words[0] in BULLETS:
        words[0] = "•"
    text = " ".join(words)
    # 'tur' modeli İngilizce satırlarda I harfini İ okuyabiliyor
    if "İ" in text and not (TR_CHARS & set(text)):
        if len({w.lower().strip(".,;:") for w in words} & EN_STOPWORDS) >= 1 or text.isupper():
            text = text.replace("İ", "I")
    return text.replace("|", "I") if re.search(r"(^|\s)\|(\s|$)", text) else text


def _group_blocks(segs):
    """Satır parçalarını alt alta gelen paragraflara toplar."""
    segs.sort(key=lambda s: (round(s["rect"].y0), s["rect"].x0))
    blocks = []
    for s in segs:
        best, best_gap = None, None
        for b in blocks:
            last = b[-1]
            ratio = s["h"] / max(last["h"], 0.1)
            gap = s["rect"].y0 - last["rect"].y1
            max_gap = 1.1 * s["h"]
            if len(b) > 1:  # paragrafın kendi satır aralığından belirgin büyük boşluk → yeni blok
                max_gap = min(max_gap, (b[-1]["rect"].y0 - b[-2]["rect"].y1) + 0.35 * s["h"])
            if s["sw"] and last["sw"]:
                ratio = s["sw"] / last["sw"]
            if not (0.9 < ratio < 1.11) or not (-0.3 * s["h"] <= gap <= max_gap):
                continue
            left_aligned = abs(s["rect"].x0 - b[0]["rect"].x0) < 1.5 * s["h"]
            ov = min(s["rect"].x1, last["rect"].x1) - max(s["rect"].x0, last["rect"].x0)
            if left_aligned or ov > 0.6 * min(s["rect"].width, last["rect"].width):
                if best is None or gap < best_gap:
                    best, best_gap = b, gap
        if best is not None:
            best.append(s)
        else:
            blocks.append([s])
    return blocks


def _colors_and_stroke(rgb, word_px, zoom):
    """Arka plan rengi (kelime kutularının çevresi), yazı rengi ve çizgi kalınlığı (piksel)."""
    H, W = rgb.shape[:2]
    pad = int(2 * zoom)
    border = []
    for (x0, y0, x1, y1) in word_px:
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
        border += [rgb[Y0, X0:X1], rgb[Y1 - 1, X0:X1], rgb[Y0:Y1, X0], rgb[Y0:Y1, X1 - 1]]
    border = np.concatenate(border).astype(np.int32)
    bg = np.median(border, axis=0)
    flat = float(np.abs(border - bg).sum(axis=1).mean()) < 6  # düz renkli zemin mi?
    inner = np.concatenate([rgb[y0:y1, x0:x1].reshape(-1, 3) for (x0, y0, x1, y1) in word_px]).astype(np.int32)
    dist = np.abs(inner - bg).sum(axis=1)
    strong = inner[dist >= 0.8 * dist.max()] if dist.max() > 30 else inner[:1]
    fg = np.median(strong, axis=0)
    # çizgi kalınlığı = 2 * alan / çevre (mürekkep maskesi üzerinde)
    thr = max(30, 0.5 * np.abs(fg - bg).sum())
    strokes = []
    for (x0, y0, x1, y1) in word_px[:12]:
        crop = rgb[y0:y1, x0:x1].astype(np.int32)
        m = (np.abs(crop - bg).sum(axis=2) > thr).astype(np.uint8)
        area = int(m.sum())
        edge = area - int(cv2.erode(m, np.ones((3, 3), np.uint8)).sum())
        if edge:
            strokes.append(2 * area / edge)
    stroke = statistics.median(strokes) if strokes else 0
    hexc = lambda c: "#%02x%02x%02x" % tuple(int(v) for v in c)
    return hexc(bg), hexc(fg), stroke, bg, fg, flat


def ocr_blocks(page, page_no, existing, folder):
    """Resme gömülü yazıları düzenlenebilir bloklara çevirir; her blok için yazısı silinmiş
    (inpainting ile arka planı yeniden oluşturulmuş) bir 'yama' görüntüsü kaydeder."""
    if not OCR_AVAILABLE:
        return []
    words, rgb, zoom = ocr_words(page, existing)
    if not words:
        return []
    regular = pymupdf.Font(fontfile=FONTS["sans"]["regular"])
    boldf = pymupdf.Font(fontfile=FONTS["sans"]["bold"])
    H, W = rgb.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    blocks = []
    for g_index, group in enumerate(_group_blocks(_segments(words, regular))):
        rect = pymupdf.Rect()
        for s in group:
            rect |= s["rect"]
        lines = [_fix_line(s["text"]) for s in group]
        text = lines[0]
        for prev, cur, line in zip(group, group[1:], lines[1:]):
            wrapped = prev["rect"].x1 > rect.x1 - 2.5 * prev["h"] and not line.startswith("•")
            text += (" " if wrapped else "\n") + line
        if sum(ch.isalnum() for ch in text) < 2:
            continue
        word_px = [tuple(int(v) for v in w["px"]) for s in group for w in s["words"]]
        bg_hex, fg_hex, stroke, bg, fg, flat = _colors_and_stroke(rgb, word_px, zoom)
        cap = statistics.median(s["h"] for s in group)
        size_h = cap / 0.74
        sws = [sg["sw"] for sg in group if sg["sw"]]
        ref = statistics.median(sws) if sws else size_h
        bold = stroke / (ref * zoom) > BOLD_STROKE_RATIO
        if os.environ.get("OCR_DEBUG"):
            print("OCR", round(stroke / (ref * zoom), 3), lines[0][:40])
        font = boldf if bold else regular
        ratios = []
        for s, line in zip(group, lines):
            tl = font.text_length(line, 1.0)
            if tl > 0 and len(line) >= 4:
                ratios.append(s["rect"].width / tl)
        size = size_h
        if ratios:
            size_w = statistics.median(ratios)
            if 0.7 * size_h <= size_w <= 1.35 * size_h:
                size = size_w * 0.98  # genişliğe göre: satırlar orijinal gibi kırılsın
        if len(group) > 1:
            gaps = [b["rect"].y0 - a["rect"].y0 for a, b in zip(group, group[1:])]
            lh = max(1.0, min(2.2, statistics.median(gaps) / size))
        else:
            lh = 1.2
        # Silinecek mürekkep maskesi
        thr = max(18, 0.06 * float(np.abs(fg - bg).sum()))
        grow = int(0.15 * cap * zoom) + 2
        # Satır parçasının tamamı taranır: Tesseract'ın atladığı harfler de silinsin
        for sg in group:
            xs = [w["px"] for w in sg["words"]]
            x0, y0 = min(p[0] for p in xs), min(p[1] for p in xs)
            x1, y1 = max(p[2] for p in xs), max(p[3] for p in xs)
            X0, Y0, X1, Y1 = max(0, x0 - grow), max(0, y0 - grow), min(W, x1 + grow), min(H, y1 + grow)
            sub = rgb[Y0:Y1, X0:X1].astype(np.int32)
            mask[Y0:Y1, X0:X1] |= (np.abs(sub - bg).sum(axis=2) > thr).astype(np.uint8)
        badge = next((w["badge"] for sg in group for w in sg["words"] if w.get("badge")), None)
        if badge:  # rozetin içindeki tüm yazı izlerini sil (okunamayan harfler dahil)
            bx0, by0, bx1, by1, inside = badge
            sub = rgb[by0:by1, bx0:bx1].astype(np.int32)
            ink = (np.abs(sub - bg).sum(axis=2) > thr).astype(np.uint8)
            ih, iw = min(ink.shape[0], inside.shape[0]), min(ink.shape[1], inside.shape[1])
            mask[by0:by0 + ih, bx0:bx0 + iw] |= ink[:ih, :iw] & (inside[:ih, :iw] > 0)
        top = rect.y0 - (size - cap) * 0.75
        blocks.append({
            "id": f"p{page_no}ocr{g_index}",
            "page": page_no, "source": "ocr",
            "x": rect.x0 - 0.5, "y": top, "w": rect.width + 3, "h": rect.y1 - top + 1,
            "text": text, "size": round(size, 2), "bold": bool(bold), "color": fg_hex,
            "lineheight": round(lh, 2), "align": "left", "bg": bg_hex,
            "single": len(group) == 1, "badge": badge is not None, "_flat": flat,
        })
    if not blocks:
        return []
    # Aynı renkteki rozetlerin yazı boyunu eşitle (OCR'ın boy tahmini tek kelimede oynak)
    badges = [b for b in blocks if b["badge"]]
    for b in badges:
        same = [o["size"] for o in badges if o["bold"] == b["bold"] and
                sum(abs(int(o["bg"][i:i + 2], 16) - int(b["bg"][i:i + 2], 16)) for i in (1, 3, 5)) < 40]
        b["_size"] = statistics.median(same)
    for b in badges:
        if 0.7 < b["_size"] / b["size"] < 1.4:
            b["size"] = round(b.pop("_size"), 2)
        else:
            b.pop("_size")

    # Inpainting: yazıları sil, arka planı çevresinden tamamla (2x çözünürlükte, hızlı)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=max(2, int(zoom)))
    f = 2.0 / zoom
    small = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    small_mask = (cv2.resize(mask, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) > 0)
    small_mask = cv2.dilate(small_mask.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    clean = cv2.inpaint(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), small_mask, 3, cv2.INPAINT_TELEA)
    for b in blocks:
        # Düz renkli zeminde silinen yerleri tam zemin rengiyle doldur (iz kalmasın)
        if b.pop("_flat", False):
            x0, y0 = max(0, int(b["x"] * 2) - 4), max(0, int(b["y"] * 2) - 4)
            x1, y1 = int((b["x"] + b["w"]) * 2) + 4, int((b["y"] + b["h"]) * 2) + 4
            m = small_mask[y0:y1, x0:x1] > 0
            r, g, bl = hex_to_rgb(b["bg"])
            clean[y0:y1, x0:x1][m] = (round(bl * 255), round(g * 255), round(r * 255))
    if os.environ.get("OCR_DEBUG"):
        cv2.imwrite(os.path.join(folder, "debug_mask.png"), small_mask)
        cv2.imwrite(os.path.join(folder, "debug_clean.png"), clean)
    for b in blocks:
        pr = pymupdf.Rect(b["x"] - 3, b["y"] - 3, b["x"] + b["w"] + 3, b["y"] + b["h"] + 3) & page.rect
        x0, y0, x1, y1 = (int(pr.x0 * 2), int(pr.y0 * 2), int(math.ceil(pr.x1 * 2)), int(math.ceil(pr.y1 * 2)))
        patch = clean[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        name = f"patch_{b['id']}.jpg"
        cv2.imwrite(os.path.join(folder, name), patch, [cv2.IMWRITE_JPEG_QUALITY, 90])
        b["patch"] = {"file": name, "rect": [x0 / 2, y0 / 2, x1 / 2, y1 / 2]}
    return blocks


def build_background(src_path, meta, out_dir):
    """Yazıları silinmiş arka plan (editörde altlık) ve yapay zekaya gösterilecek orijinal sayfa görüntüleri."""
    doc = pymupdf.open(src_path)
    for page in doc:
        page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False).save(
            os.path.join(out_dir, f"orig{page.number}.jpg"), jpg_quality=80)
    strip_original_text(doc, meta["blocks"], out_dir)
    for page in doc:
        pix = page.get_pixmap(matrix=pymupdf.Matrix(RENDER_ZOOM, RENDER_ZOOM), alpha=False)
        pix.save(os.path.join(out_dir, f"page{page.number}.jpg"), jpg_quality=88)
    doc.close()


def strip_original_text(doc, blocks, folder):
    """Orijinal yazıları kaldırır: metin katmanını redaksiyonla siler (resim ve çizimlere dokunmaz),
    resme gömülü (OCR) yazıların üstüne inpainting yaması koyar."""
    for page in doc:
        page_blocks = [b for b in blocks if b["page"] == page.number]
        has_pdf = False
        for b in page_blocks:
            if b["source"] == "pdf":
                r = pymupdf.Rect(b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
                page.add_redact_annot(r, fill=False)
                has_pdf = True
        if has_pdf:
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                                  graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
        for b in page_blocks:
            if b["source"] != "ocr":
                continue
            patch = b.get("patch")
            if patch and os.path.exists(os.path.join(folder, patch["file"])):
                page.insert_image(pymupdf.Rect(patch["rect"]), filename=os.path.join(folder, patch["file"]),
                                  keep_proportion=False, overlay=True)
            else:
                r = pymupdf.Rect(b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
                page.draw_rect(r, color=None, fill=hex_to_rgb(b["bg"]), overlay=True)


def analyse_pdf(doc_id, path):
    folder = os.path.join(DATA_DIR, doc_id)
    doc = pymupdf.open(path)
    blocks, font_names, pages = [], [], []
    for page in doc:
        text_blocks = extract_text_blocks(page, page.number, font_names)
        blocks.extend(text_blocks)
        blocks.extend(ocr_blocks(page, page.number, text_blocks, folder))
        pages.append({"w": page.rect.width, "h": page.rect.height})
    doc.close()
    has_text_layer = any(b["source"] == "pdf" for b in blocks)
    meta = {"doc_id": doc_id, "pages": pages, "blocks": blocks,
            "family": pick_family(font_names) if has_text_layer else "sans", "ocr": OCR_AVAILABLE,
            "ocr_blocks": sum(b["source"] == "ocr" for b in blocks)}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    build_background(path, meta, folder)
    return meta


# ---------------------------------------------------------------------------
# PDF dışa aktarma (≤ 1 MB)
# ---------------------------------------------------------------------------
def fit_textbox(page, rect, text, fontname, size, color, align, lineheight):
    """Metni kutuya sığdırır: gerekirse önce kutuyu aşağı uzatır, sonra yazıyı küçültür."""
    page_bottom = page.rect.y1 - 4
    for attempt in range(40):
        fs = size * (1 - 0.025 * max(0, attempt - 8))
        r = pymupdf.Rect(rect)
        if attempt <= 8:
            r.y1 = min(page_bottom, rect.y1 + attempt * size * 0.6)
        else:
            r.y1 = min(page_bottom, rect.y1 + 8 * size * 0.6)
        shape = page.new_shape()
        rc = shape.insert_textbox(r, text, fontname=fontname, fontsize=fs, color=color,
                                  align=align, lineheight=lineheight)
        if rc >= 0 or fs < size * 0.55:
            shape.commit()
            return


def shrink_images(doc, quality):
    for page in doc:
        for img in page.get_images(full=True):
            xref = img[0]
            try:
                pix = pymupdf.Pixmap(doc, xref)
                if pix.alpha or pix.n > 4:
                    continue
                if pix.n == 4:
                    pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                steps = 0
                while pix.width / (2 ** steps) > 1400:
                    steps += 1
                if steps:
                    pix.shrink(steps)
                page.replace_image(xref, stream=pix.tobytes("jpg", jpg_quality=quality))
            except Exception:
                continue


def export_pdf(doc_id, blocks):
    folder = doc_dir(doc_id)
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    family = FONTS.get(meta.get("family", "sans"), FONTS["sans"])

    doc = pymupdf.open(os.path.join(folder, "original.pdf"))
    strip_original_text(doc, meta["blocks"], folder)
    align_map = {"left": pymupdf.TEXT_ALIGN_LEFT, "center": pymupdf.TEXT_ALIGN_CENTER,
                 "right": pymupdf.TEXT_ALIGN_RIGHT, "justify": pymupdf.TEXT_ALIGN_JUSTIFY}
    font_obj = {k: pymupdf.Font(fontfile=v) for k, v in family.items()}
    for page in doc:
        page.insert_font(fontname="CVR", fontfile=family["regular"])
        page.insert_font(fontname="CVB", fontfile=family["bold"])
        for b in blocks:
            if b.get("deleted") or int(b.get("page", -1)) != page.number:
                continue
            text = (b.get("text") or "").strip("\n")
            if not text.strip():
                continue
            rect = pymupdf.Rect(float(b["x"]), float(b["y"]),
                                float(b["x"]) + float(b["w"]), float(b["y"]) + float(b["h"]))
            rect = rect + (-0.5, -1, 1.5, 1)
            size = float(b.get("size", 10))
            single = b.get("single")
            if single is None:
                single = float(b["h"]) < size * 1.8
            if single and "\n" not in text:
                need = font_obj["bold" if b.get("bold") else "regular"].text_length(text, size) + 2
                if need > rect.width:
                    rect.x1 = min(page.rect.x1 - 4, rect.x0 + need)
            fit_textbox(page, rect, text, "CVB" if b.get("bold") else "CVR",
                        float(b.get("size", 10)), hex_to_rgb(b.get("color")),
                        align_map.get(b.get("align"), 0), float(b.get("lineheight") or 1.2))

    try:
        doc.subset_fonts()  # sadece kullanılan harfler gömülür → dosya küçülür
    except Exception:
        pass
    data = doc.tobytes(garbage=4, deflate=True, deflate_images=True, deflate_fonts=True, clean=True)
    for quality in (80, 65, 50, 38, 28):
        if len(data) <= MAX_PDF_BYTES:
            break
        shrink_images(doc, quality)
        data = doc.tobytes(garbage=4, deflate=True, deflate_images=True, deflate_fonts=True, clean=True)
    doc.close()
    return data


# ---------------------------------------------------------------------------
# İlan okuma + Gemini
# ---------------------------------------------------------------------------
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
}


def _linkedin_job(url):
    """LinkedIn ilanları giriş ister; ilanın herkese açık 'guest' sürümünü okur."""
    m = re.search(r"(?:currentJobId=|/jobs/view/(?:[^/?]*-)?)(\d{6,})", url)
    if not m:
        return None
    api = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{m.group(1)}"
    resp = requests.get(api, headers=HTTP_HEADERS, timeout=20)
    if resp.status_code != 200:
        return None
    soup = BeautifulSoup(resp.text, "html.parser")
    parts = []
    for sel in ("h2.top-card-layout__title", "a.topcard__org-name-link", "span.topcard__flavor--bullet"):
        el = soup.select_one(sel)
        if el:
            parts.append(el.get_text(" ", strip=True))
    body = soup.select_one("div.show-more-less-html__markup") or soup.select_one("section.description")
    if body:
        parts.append(body.get_text("\n", strip=True))
    for li in soup.select("li.description__job-criteria-item"):
        parts.append(li.get_text(": ", strip=True))
    text = "\n".join(parts).strip()
    return text if len(text) > 200 else None


def fetch_job_text(url):
    if "linkedin.com" in url:
        text = _linkedin_job(url)
        if text:
            return text[:15000]
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=20)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    # Birçok ilan sitesi JSON-LD JobPosting yayınlar: önce onu dene
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except (ValueError, TypeError):
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for item in items:
            if isinstance(item, dict) and item.get("@type") == "JobPosting":
                desc = BeautifulSoup(item.get("description", ""), "html.parser").get_text("\n")
                org = item.get("hiringOrganization")
                parts = [item.get("title", ""), org.get("name", "") if isinstance(org, dict) else "", desc]
                text = "\n".join(p for p in parts if p).strip()
                if len(text) > 200:
                    return text[:15000]
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "svg", "form"]):
        tag.decompose()
    text = re.sub(r"\n\s*\n+", "\n", soup.get_text("\n")).strip()
    return text[:15000]


PROMPT = """Sen deneyimli bir İK uzmanı ve CV danışmanısın. Sana bir iş ilanı, adayın CV'sinin sayfa
görüntüleri ve CV'nin düzenlenebilir metin blokları veriliyor. Görevin, CV'yi bu ilana daha uygun
hâle getirecek somut değişiklik önerileri üretmek.

Bloklar OCR ile okunmuş olabilir ve harf hataları içerebilir; doğru metin için GÖRÜNTÜYÜ esas al.

KESİN KURALLAR:
- Adayın CV'de olmayan bir deneyimi, şirketi, tarihi, sertifikayı veya beceriyi ASLA uydurma.
  Sadece mevcut bilgiyi yeniden ifade et, öne çıkar, ilandaki anahtar kelimelerle hizala.
- CV'de olmayan ama ilanda istenen beceriler için "degistir" önerisi verme; bunları "genel"
  türünde "Bu beceriye sahipsen ekle" şeklinde öner (block_id boş).
- "degistir" önerisinde block_id listedeki bir kimlik olmalı ve "onerilen" o bloğun TAM YENİ
  METNİDİR (yalnızca değişen kısım değil). Uzunluğu orijinale yakın tut (en fazla %25 daha uzun),
  çünkü CV tasarımı sabit. Bloktaki satır sonlarını (\\n) ve madde işaretlerini koru.
- CV hangi dildeyse önerileri o dilde yaz. Gerekçeleri ve özeti Türkçe yaz.
- Ad-soyad, telefon, e-posta, adres gibi blokları değiştirme.
- En etkili 4-10 öneri ver; önemsiz kelime oyunlarıyla doldurma.

İŞ İLANI:
<<<
{job}
>>>

CV BLOKLARI ([id] metin):
<<<
{cv}
>>>
"""

ANALYSIS_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "uyum_puani": {"type": "INTEGER", "description": "0-100 arası uyum puanı"},
        "ozet": {"type": "STRING"},
        "eksik_anahtar_kelimeler": {"type": "ARRAY", "items": {"type": "STRING"}},
        "oneriler": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "tur": {"type": "STRING", "description": "degistir veya genel"},
                    "block_id": {"type": "STRING", "nullable": True},
                    "onerilen": {"type": "STRING"},
                    "gerekce": {"type": "STRING"},
                },
                "required": ["tur", "onerilen", "gerekce"],
            },
        },
    },
    "required": ["uyum_puani", "ozet", "eksik_anahtar_kelimeler", "oneriler"],
}

OCR_FIX_PROMPT = """Aşağıda bir CV'nin sayfa görüntüleri ve bu görüntülerden OCR ile çıkarılmış metin
blokları var. Her bloğun yanında sayfadaki yaklaşık konumu (sol %, üst %) yazıyor.

Görevin: görüntüye bakarak OCR hatalarını düzeltmek (yanlış/eksik harfler, Türkçe karakterler
ç ğ ı İ ö ş ü, I/l/| karışıklığı, eksik madde işaretleri, @ . / gibi işaretler).
- Sadece görüntüde gerçekten yazanı yaz; yeniden ifade etme, çevirme, ekleme yapma.
- Bloğun satır yapısını koru: görüntüde ayrı satırda / madde işaretiyle başlayan satırlar
  arasında \\n kullan; aynı paragrafın kaydırılmış satırlarını boşlukla birleştir.
- Yalnızca DEĞİŞMESİ GEREKEN blokları döndür. Hatasız blokları listeye koyma.

BLOKLAR:
{blocks}
"""

OCR_FIX_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "duzeltmeler": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {"block_id": {"type": "STRING"}, "text": {"type": "STRING"}},
                "required": ["block_id", "text"],
            },
        }
    },
    "required": ["duzeltmeler"],
}


def page_image_parts(doc_id, max_pages=3):
    """Yapay zekaya gösterilecek orijinal sayfa görüntüleri."""
    folder = doc_dir(doc_id)
    parts = []
    for n in range(max_pages):
        path = os.path.join(folder, f"orig{n}.jpg")
        if not os.path.exists(path):
            break
        with open(path, "rb") as f:
            parts.append({"inline_data": {"mime_type": "image/jpeg",
                                          "data": base64.b64encode(f.read()).decode()}})
    return parts


def call_gemini(parts, schema):
    """Gemini'yi yapılandırılmış (şemalı) JSON çıktısıyla çağırır. Model yoğunsa / yoksa
    sıradakine geçer, bozuk JSON gelirse onarmayı ve bir kez yeniden sormayı dener."""
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY tanımlı değil. .env dosyasına Google AI Studio anahtarını ekleyin.")
    models = [GEMINI_MODEL] + [m for m in GEMINI_FALLBACKS if m != GEMINI_MODEL]
    body = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 16384,
                             "responseMimeType": "application/json", "responseSchema": schema},
    }
    last_error = None
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        for attempt in range(2):
            try:
                resp = requests.post(url, json=body, timeout=150, headers={"x-goog-api-key": GEMINI_API_KEY})
            except requests.RequestException as exc:
                last_error = f"{model}: bağlantı hatası ({exc})"
                break
            if resp.status_code in (404, 429, 500, 503):
                last_error = f"{model}: HTTP {resp.status_code} {resp.text[:200]}"
                break
            if resp.status_code == 400 and "responseSchema" in resp.text and "responseSchema" in body["generationConfig"]:
                body["generationConfig"].pop("responseSchema")  # şemayı desteklemeyen model
                continue
            if resp.status_code != 200:
                raise RuntimeError(f"Gemini hatası (HTTP {resp.status_code}): {resp.text[:400]}")
            data = resp.json()
            try:
                cand = data["candidates"][0]
                text = "".join(p.get("text", "") for p in cand["content"]["parts"] if not p.get("thought"))
            except (KeyError, IndexError):
                last_error = f"{model}: boş yanıt ({json.dumps(data)[:200]})"
                break
            try:
                return parse_json(text), model
            except ValueError as exc:
                last_error = f"{model}: JSON okunamadı ({exc}; bitiş nedeni: {cand.get('finishReason')})"
                continue  # aynı modele bir kez daha sor
    raise RuntimeError(f"Yapay zekadan geçerli yanıt alınamadı. Son hata: {last_error}")


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    candidates = [text]
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for cand in list(candidates):
        candidates.append(re.sub(r",\s*([}\]])", r"\1", cand))  # sondaki virgüller
    for cand in candidates:
        try:
            return json.loads(cand)
        except ValueError:
            continue
    raise ValueError("geçersiz JSON")


def blocks_for_prompt(blocks, pages, with_pos=False):
    lines = []
    for b in blocks:
        if b.get("deleted") or not (b.get("text") or "").strip():
            continue
        text = b["text"].replace("\n", "\\n")
        if with_pos:
            p = pages[int(b["page"])] if int(b["page"]) < len(pages) else {"w": 1, "h": 1}
            pos = f" (sayfa {int(b['page']) + 1}, sol %{round(100 * b['x'] / p['w'])}, üst %{round(100 * b['y'] / p['h'])})"
        else:
            pos = ""
        lines.append(f"[{b['id']}]{pos} {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Rotalar
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.get("/editor/<doc_id>")
def editor(doc_id):
    doc_dir(doc_id)
    return Response(EDITOR_HTML, mimetype="text/html")


@app.get("/healthz")
def healthz():
    return jsonify(ok=True, ocr=OCR_AVAILABLE, ai=bool(GEMINI_API_KEY), model=GEMINI_MODEL)


@app.get("/fonts/<family>/<weight>.ttf")
def font_file(family, weight):
    path = FONTS.get(family, {}).get(weight)
    if not path:
        abort(404)
    return send_file(path, mimetype="font/ttf", max_age=86400)


@app.post("/api/upload")
def upload():
    cleanup_old_docs()
    file = request.files.get("cv")
    if not file or not file.filename:
        return jsonify(error="Lütfen bir CV dosyası seçin."), 400
    raw = file.read()
    name = file.filename.lower()
    try:
        if name.endswith(".pdf"):
            src = pymupdf.open(stream=raw, filetype="pdf")
        elif name.endswith((".png", ".jpg", ".jpeg")):
            img = pymupdf.open(stream=raw, filetype=name.rsplit(".", 1)[1])
            src = pymupdf.open("pdf", img.convert_to_pdf())
        else:
            return jsonify(error="Sadece PDF, PNG veya JPG yükleyebilirsiniz."), 400
    except Exception:
        return jsonify(error="Dosya açılamadı. Bozuk veya şifreli olabilir."), 400
    if src.is_encrypted or src.page_count == 0:
        return jsonify(error="Şifreli veya boş PDF desteklenmiyor."), 400
    if src.page_count > 5:
        return jsonify(error="CV en fazla 5 sayfa olabilir."), 400

    doc_id = uuid.uuid4().hex
    folder = os.path.join(DATA_DIR, doc_id)
    os.makedirs(folder)
    path = os.path.join(folder, "original.pdf")
    src.save(path, garbage=3, deflate=True)
    src.close()
    try:
        meta = analyse_pdf(doc_id, path)
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        return jsonify(error=f"CV okunamadı: {exc}"), 500
    return jsonify(doc_id=doc_id, blocks=len(meta["blocks"]))


@app.get("/api/doc/<doc_id>")
def get_doc(doc_id):
    folder = doc_dir(doc_id)
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    meta["ai"] = bool(GEMINI_API_KEY)
    return jsonify(meta)


@app.get("/api/doc/<doc_id>/page/<int:n>.jpg")
def page_image(doc_id, n):
    path = os.path.join(doc_dir(doc_id), f"page{n}.jpg")
    if not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype="image/jpeg", max_age=3600)


@app.post("/api/analyze")
def analyze():
    payload = request.get_json(force=True, silent=True) or {}
    job_url = (payload.get("job_url") or "").strip()
    job_text = (payload.get("job_text") or "").strip()
    blocks = payload.get("blocks") or []
    doc_id = payload.get("doc_id", "")
    if job_url and not job_text:
        if not re.match(r"^https?://", job_url):
            return jsonify(error="İlan adresi http:// veya https:// ile başlamalı."), 400
        try:
            job_text = fetch_job_text(job_url)
        except Exception as exc:
            return jsonify(error=f"İlan sayfası okunamadı ({exc}). İlan metnini kopyalayıp yapıştırın.",
                           need_text=True), 422
        if len(job_text) < 300:
            return jsonify(error="İlan sayfasından yeterli metin alınamadı (site giriş istiyor veya "
                                 "içerik JavaScript ile yükleniyor olabilir). İlan metnini yapıştırın.",
                           need_text=True), 422
    if len(job_text) < 50:
        return jsonify(error="İlan URL'i veya ilan metni gerekli.", need_text=True), 400

    cv_lines = blocks_for_prompt(blocks, [])
    if not cv_lines:
        return jsonify(error="CV'de okunabilir metin bulunamadı."), 400
    prompt = PROMPT.replace("{job}", job_text[:15000]).replace("{cv}", cv_lines[:20000])
    parts = [{"text": prompt}] + (page_image_parts(doc_id) if doc_id else [])
    try:
        result, model = call_gemini(parts, ANALYSIS_SCHEMA)
    except Exception as exc:
        return jsonify(error=str(exc)), 502

    valid_ids = {b["id"] for b in blocks}
    suggestions = []
    for i, s in enumerate(result.get("oneriler") or []):
        if not isinstance(s, dict) or not (s.get("onerilen") or "").strip():
            continue
        kind = "degistir" if s.get("tur") == "degistir" else "genel"
        bid = s.get("block_id")
        if kind == "degistir" and bid not in valid_ids:
            kind, bid = "genel", None
        suggestions.append({"id": f"s{i}", "tur": kind, "block_id": bid,
                            "onerilen": s["onerilen"].strip().replace("\\n", "\n"),
                            "gerekce": (s.get("gerekce") or "").strip()})
    return jsonify(
        model=model,
        uyum_puani=result.get("uyum_puani"),
        ozet=result.get("ozet", ""),
        eksik_anahtar_kelimeler=result.get("eksik_anahtar_kelimeler") or [],
        oneriler=suggestions,
        job_preview=job_text[:400],
    )


@app.post("/api/ocr-fix")
def ocr_fix():
    """OCR ile okunan blokları, sayfa görüntüsüne bakan yapay zekaya düzelttirir."""
    payload = request.get_json(force=True, silent=True) or {}
    doc_id = payload.get("doc_id", "")
    folder = doc_dir(doc_id)
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    blocks = [b for b in (payload.get("blocks") or []) if b.get("source") == "ocr" and not b.get("deleted")]
    if not blocks:
        return jsonify(duzeltmeler=[])
    prompt = OCR_FIX_PROMPT.replace("{blocks}", blocks_for_prompt(blocks, meta["pages"], with_pos=True))
    try:
        result, model = call_gemini([{"text": prompt}] + page_image_parts(doc_id), OCR_FIX_SCHEMA)
    except Exception as exc:
        return jsonify(error=str(exc)), 502
    current = {b["id"]: b["text"] for b in blocks}
    fixes = []
    for item in result.get("duzeltmeler") or []:
        bid, text = item.get("block_id"), (item.get("text") or "").replace("\\n", "\n").strip()
        if bid in current and text and text != current[bid]:
            fixes.append({"block_id": bid, "text": text})
    return jsonify(model=model, duzeltmeler=fixes)


@app.post("/api/export")
def export():
    payload = request.get_json(force=True, silent=True) or {}
    doc_id = payload.get("doc_id", "")
    blocks = payload.get("blocks") or []
    try:
        data = export_pdf(doc_id, blocks)
    except Exception as exc:
        if getattr(exc, "code", None) == 404:
            raise
        return jsonify(error=f"PDF oluşturulamadı: {exc}"), 500
    resp = send_file(io.BytesIO(data), mimetype="application/pdf", as_attachment=True,
                     download_name="CV.pdf")
    resp.headers["X-PDF-Size"] = str(len(data))
    return resp


# ---------------------------------------------------------------------------
# Arayüz
# ---------------------------------------------------------------------------
BASE_CSS = r"""
:root{--bg:#f4f5f7;--panel:#fff;--ink:#1d2330;--muted:#6b7280;--line:#e2e5ea;--accent:#2557d6;
--accent-soft:#e8eefc;--ok:#16794a;--ok-soft:#e3f4ea;--bad:#b42318;--bad-soft:#fdecea;--warn:#a15c07}
*{box-sizing:border-box}html,body{margin:0;height:100%}
body{font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--ink)}
button{font:inherit;cursor:pointer;border:1px solid var(--line);background:#fff;color:var(--ink);
border-radius:8px;padding:7px 12px}button:hover{border-color:#c5cad3}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
button.primary:hover{filter:brightness(1.08)}button:disabled{opacity:.5;cursor:default}
input,textarea{font:inherit;border:1px solid var(--line);border-radius:8px;padding:9px 11px;width:100%;
background:#fff;color:var(--ink)}input:focus,textarea:focus{outline:2px solid var(--accent-soft);border-color:var(--accent)}
.muted{color:var(--muted)}.err{color:var(--bad)}
"""

INDEX_HTML = r"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CV Asistanı</title>
<style>""" + BASE_CSS + r"""
.wrap{max-width:720px;margin:48px auto;padding:0 20px}
h1{font-size:28px;margin:0 0 6px}.lead{margin:0 0 28px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:22px;margin-bottom:16px}
.card h2{font-size:16px;margin:0 0 4px}.card p{margin:0 0 14px}
.drop{border:2px dashed var(--line);border-radius:12px;padding:28px;text-align:center;cursor:pointer;transition:.15s}
.drop.over,.drop:hover{border-color:var(--accent);background:var(--accent-soft)}
.drop strong{display:block;font-size:15px}.file-name{margin-top:8px;font-weight:600;color:var(--accent)}
details{margin-top:10px}summary{cursor:pointer;color:var(--accent)}
textarea{min-height:140px;margin-top:8px;resize:vertical}
.actions{display:flex;gap:10px;flex-wrap:wrap;margin-top:6px}
.actions button{padding:11px 18px}
.status{margin-top:14px;min-height:22px}
.step{display:inline-flex;width:22px;height:22px;border-radius:50%;background:var(--accent);color:#fff;
align-items:center;justify-content:center;font-size:12px;font-weight:700;margin-right:8px}
</style></head><body><div class="wrap">
<h1>CV Asistanı</h1>
<p class="lead muted">CV'ni yükle; istersen başvuracağın ilanı ver, yapay zeka CV'ni ilana göre okuyup değişiklik önersin.
Onayladığın öneriler CV'ne işlenir, tasarım aynen korunur.</p>

<div class="card">
  <h2><span class="step">1</span>CV'ni yükle</h2>
  <p class="muted">PDF, PNG veya JPG. Resme gömülü yazılar OCR ile okunur.</p>
  <label class="drop" id="drop"><input type="file" id="cv" accept=".pdf,.png,.jpg,.jpeg" hidden>
    <strong>Dosyayı buraya sürükle veya tıkla</strong><span class="muted">en fazla 5 sayfa</span>
    <div class="file-name" id="fileName"></div></label>
</div>

<div class="card">
  <h2><span class="step">2</span>Başvuracağın ilan <span class="muted" style="font-weight:400">(isteğe bağlı)</span></h2>
  <p class="muted">İlan adresini gir. Bazı siteler (ör. LinkedIn) giriş istediği için okunamayabilir; o zaman metni yapıştır.</p>
  <input id="jobUrl" type="url" placeholder="https://... ilan adresi">
  <details id="pasteBox"><summary>İlan metnini yapıştır</summary>
    <textarea id="jobText" placeholder="İlanın tamamını buraya yapıştır"></textarea></details>
</div>

<div class="actions">
  <button class="primary" id="btnAnalyze">İlana göre analiz et ve düzenle</button>
  <button id="btnDirect">Analizsiz, direkt editöre geç</button>
</div>
<div class="status" id="status"></div>
</div>
<script>
const $=id=>document.getElementById(id);
const drop=$('drop'), input=$('cv');
input.onchange=()=>{$('fileName').textContent=input.files[0]?input.files[0].name:''};
['dragenter','dragover'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('over')}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('over')}));
drop.addEventListener('drop',ev=>{if(ev.dataTransfer.files.length){input.files=ev.dataTransfer.files;input.onchange()}});

async function go(withJob){
  const status=$('status');status.className='status';
  if(!input.files[0]){status.className='status err';status.textContent='Önce CV dosyanı seç.';return}
  const url=$('jobUrl').value.trim(), text=$('jobText').value.trim();
  if(withJob && !url && !text){status.className='status err';status.textContent='İlan adresi veya ilan metni gir (ya da direkt editöre geç).';return}
  $('btnAnalyze').disabled=$('btnDirect').disabled=true;
  status.textContent='CV okunuyor (OCR dahil, birkaç saniye sürebilir)…';
  const fd=new FormData();fd.append('cv',input.files[0]);
  try{
    const r=await fetch('/api/upload',{method:'POST',body:fd});const j=await r.json();
    if(!r.ok) throw new Error(j.error||'Yükleme başarısız');
    if(withJob) sessionStorage.setItem('job_'+j.doc_id,JSON.stringify({url,text}));
    location.href='/editor/'+j.doc_id+(withJob?'?analyze=1':'');
  }catch(e){status.className='status err';status.textContent=e.message;
    $('btnAnalyze').disabled=$('btnDirect').disabled=false}
}
$('btnAnalyze').onclick=()=>go(true);$('btnDirect').onclick=()=>go(false);
</script></body></html>"""

EDITOR_HTML = r"""<!DOCTYPE html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CV Editörü</title>
<style>""" + BASE_CSS + r"""
body{display:grid;grid-template-rows:auto 1fr;height:100vh;overflow:hidden}
.ribbon{display:flex;align-items:center;gap:6px;flex-wrap:wrap;padding:8px 12px;background:var(--panel);
border-bottom:1px solid var(--line)}
.ribbon .group{display:flex;align-items:center;gap:4px;padding:0 8px;border-right:1px solid var(--line)}
.ribbon .group:last-child{border-right:0}.ribbon button{padding:5px 9px;min-width:32px}
.ribbon button.on{background:var(--accent-soft);border-color:var(--accent);color:var(--accent)}
.ribbon .brand{font-weight:700;margin-right:6px}.ribbon .grow{flex:1}
.ribbon input[type=color]{width:34px;height:30px;padding:2px;border-radius:6px}
.ribbon .size{min-width:38px;text-align:center;font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:1fr 380px;min-height:0}
.canvas{overflow:auto;padding:24px;display:flex;flex-direction:column;align-items:center;gap:24px}
.page{position:relative;background:#fff;box-shadow:0 2px 14px rgba(0,0,0,.12);flex:none}
.page img{position:absolute;inset:0;width:100%;height:100%;user-select:none;pointer-events:none}
.blk{position:absolute;white-space:pre-wrap;word-wrap:break-word;overflow-wrap:break-word;cursor:move;
outline:1px dashed transparent;outline-offset:1px;font-family:"CVFont"}
.blk:hover{outline-color:#9db4ee}
.blk.sel{outline:1.5px solid var(--accent)}
.blk.editing{cursor:text;outline:2px solid var(--accent);background:rgba(255,255,255,.6)}
.blk.flash{animation:flash 1.6s ease}
.blk.hl{outline:2px solid #f59e0b;background:rgba(253,230,138,.35)}
@keyframes flash{0%,40%{background:rgba(22,121,74,.25)}100%{background:transparent}}
.blk .h{position:absolute;right:-5px;bottom:-5px;width:10px;height:10px;background:var(--accent);
border-radius:2px;cursor:nwse-resize;display:none}.blk.sel .h{display:block}
aside{border-left:1px solid var(--line);background:var(--panel);overflow:auto;padding:16px}
aside h3{margin:0 0 8px;font-size:15px}
.score{display:flex;align-items:center;gap:12px;margin:8px 0 12px}
.ring{width:58px;height:58px;border-radius:50%;display:grid;place-items:center;font-weight:700;font-size:17px}
.chips{display:flex;flex-wrap:wrap;gap:5px;margin:6px 0 14px}
.chip{background:#fff4e5;color:var(--warn);border-radius:20px;padding:2px 9px;font-size:12px}
.sug{border:1px solid var(--line);border-radius:10px;padding:11px;margin-bottom:10px;transition:.15s}
.sug.done{background:var(--ok-soft);border-color:#b7e1c8}.sug.rej{opacity:.55}
.sug .tag{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.04em;color:var(--accent)}
.sug .tag.gen{color:var(--warn)}
.sug .old{font-size:12.5px;color:var(--muted);text-decoration:line-through;margin:6px 0;white-space:pre-wrap;
max-height:90px;overflow:auto}
.sug textarea{font-size:13px;min-height:70px;padding:7px;margin:4px 0}
.sug .why{font-size:12.5px;color:var(--muted);margin:4px 0 8px}
.sug .btns{display:flex;gap:6px}.sug .btns button{padding:5px 10px;font-size:13px}
.ok{background:var(--ok)!important;border-color:var(--ok)!important;color:#fff!important}
.toast{position:fixed;bottom:18px;left:50%;transform:translateX(-50%);background:#1d2330;color:#fff;
padding:9px 16px;border-radius:8px;opacity:0;transition:.2s;pointer-events:none;z-index:9}
.toast.show{opacity:1}
.spinner{width:18px;height:18px;border:2.5px solid var(--accent-soft);border-top-color:var(--accent);
border-radius:50%;animation:spin .8s linear infinite;display:inline-block;vertical-align:middle;margin-right:8px}
@keyframes spin{to{transform:rotate(360deg)}}
.ocr-box{border:1px solid var(--line);border-radius:10px;padding:10px;margin-bottom:14px;font-size:13px;background:#fafbfc}
.ocr-box button{padding:4px 9px;font-size:12.5px;margin-top:6px}
.form-row{display:flex;flex-direction:column;gap:8px;margin-bottom:12px}
.form-row textarea{min-height:90px}
hr{border:0;border-top:1px solid var(--line);margin:16px 0}
</style></head><body>
<div class="ribbon">
  <span class="brand">CV Editörü</span>
  <div class="group">
    <button id="tNew" title="Yeni metin kutusu (sayfaya tıkla)">＋ Metin</button>
    <button id="tCopy" title="Kopyala (Ctrl+C)">Kopyala</button>
    <button id="tPaste" title="Yapıştır (Ctrl+V)">Yapıştır</button>
    <button id="tDel" title="Sil (Delete)">Sil</button>
  </div>
  <div class="group">
    <button id="tSmaller" title="Yazıyı küçült">A−</button><span class="size" id="tSize">–</span>
    <button id="tBigger" title="Yazıyı büyüt">A+</button>
    <button id="tBold" title="Kalın"><b>K</b></button>
    <input type="color" id="tColor" title="Yazı rengi">
  </div>
  <div class="group">
    <button data-al="left" title="Sola hizala">⯇</button><button data-al="center" title="Ortala">≡</button>
    <button data-al="right" title="Sağa hizala">⯈</button><button data-al="justify" title="İki yana yasla">☰</button>
  </div>
  <div class="group"><button id="tUndo" title="Geri al (Ctrl+Z)">↶ Geri al</button></div>
  <div class="group"><button id="zOut" title="Uzaklaştır">−</button><span class="size" id="zVal">100%</span>
    <button id="zIn" title="Yakınlaştır">+</button><button id="zFit" title="Sayfayı ekrana sığdır">Sığdır</button></div>
  <span class="grow"></span>
  <a href="/" style="margin-right:8px;color:var(--muted)">Yeni CV</a>
  <button class="primary" id="tExport">PDF indir</button>
</div>
<main>
  <div class="canvas" id="canvas"></div>
  <aside id="side">
    <div id="ocrArea"></div>
    <h3>Yapay zeka önerileri</h3>
    <div id="aiArea"></div>
    <hr>
    <p class="muted" style="font-size:12.5px;margin:0">İpucu: Kutuya tıkla → seç, çift tıkla → yazıyı düzenle,
    sürükle → taşı, sağ alt köşe → boyutlandır. Öneri kartının üstüne gelince ilgili yer CV'de vurgulanır.</p>
  </aside>
</main>
<div class="toast" id="toast"></div>
<script>
const $=id=>document.getElementById(id);
const DOC=location.pathname.split('/').pop();
let SCALE=1.5;
let meta=null, blocks=[], selected=null, editing=null, clipboard=null, undoStack=[], addMode=false, analysis=null;

function toast(msg){const t=$('toast');t.textContent=msg;t.classList.add('show');clearTimeout(t._h);t._h=setTimeout(()=>t.classList.remove('show'),2200)}
function snapshot(){undoStack.push(JSON.stringify(blocks));if(undoStack.length>80)undoStack.shift()}
function undo(){if(!undoStack.length)return toast('Geri alınacak işlem yok');blocks=JSON.parse(undoStack.pop());selected=null;renderBlocks()}
function esc(s){return (s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}

async function load(){
  const r=await fetch('/api/doc/'+DOC);meta=await r.json();blocks=meta.blocks.map(b=>({...b}));
  const ff=new FontFace('CVFont',`url(/fonts/${meta.family}/regular.ttf)`);
  const fb=new FontFace('CVFont',`url(/fonts/${meta.family}/bold.ttf)`,{weight:'700'});
  try{await Promise.all([ff.load(),fb.load()]);document.fonts.add(ff);document.fonts.add(fb)}catch(e){}
  fitZoom(false);renderPages();renderBlocks();
  await runOcrFix(true);
  initAI();
}
function fitZoom(rerender=true){
  const maxW=Math.max(...meta.pages.map(p=>p.w));
  SCALE=Math.max(0.4,Math.min(2,($('canvas').clientWidth-56)/maxW));
  if(rerender){renderPages();renderBlocks()}
}
function setZoom(z){finishEdit();SCALE=Math.max(0.3,Math.min(3,z));renderPages();renderBlocks()}
$('zIn').onclick=()=>setZoom(SCALE*1.15);$('zOut').onclick=()=>setZoom(SCALE/1.15);$('zFit').onclick=()=>{finishEdit();fitZoom()};
function renderPages(){
  $('zVal').textContent=Math.round(SCALE/1.5*100)+'%';
  const canvas=$('canvas');canvas.innerHTML='';
  meta.pages.forEach((p,i)=>{
    const d=document.createElement('div');d.className='page';d.dataset.page=i;
    d.style.width=p.w*SCALE+'px';d.style.height=p.h*SCALE+'px';
    d.innerHTML=`<img src="/api/doc/${DOC}/page/${i}.jpg">`;
    d.addEventListener('mousedown',e=>{if(e.target===d)pageClick(e,i,d)});
    canvas.appendChild(d);
  });
}

function renderBlocks(){
  document.querySelectorAll('.blk').forEach(n=>n.remove());
  blocks.forEach(b=>{if(b.deleted)return;
    const page=document.querySelector(`.page[data-page="${b.page}"]`);if(!page)return;
    const el=document.createElement('div');el.className='blk';el.dataset.id=b.id;
    page.appendChild(el);applyStyle(el,b);
    el.addEventListener('mousedown',e=>blockDown(e,b,el));
    el.addEventListener('dblclick',()=>startEdit(b,el));
  });
  if(selected) markSelected(selected);
  syncRibbon();
}
function isSingle(b){if(b.single===undefined)b.single=!b.text.includes('\n')&&b.h<b.size*1.8;return b.single&&!b.text.includes('\n')}
function applyStyle(el,b){
  const single=isSingle(b), maxW=(meta.pages[b.page].w-b.x-6)*SCALE;
  Object.assign(el.style,{left:b.x*SCALE+'px',top:b.y*SCALE+'px',minHeight:b.h*SCALE+'px',
    width:single?'max-content':b.w*SCALE+'px',minWidth:single?b.w*SCALE+'px':'',maxWidth:single?Math.max(maxW,b.w*SCALE)+'px':'',
    fontSize:b.size*SCALE+'px',fontWeight:b.bold?700:400,color:b.color,lineHeight:b.lineheight,textAlign:b.align});
  if(editing!==b.id){el.textContent=b.text;const h=document.createElement('span');h.className='h';el.appendChild(h);
    h.addEventListener('mousedown',e=>resizeDown(e,b,el))}
  if(single&&el.isConnected){const w=el.offsetWidth/SCALE;if(w>b.w+0.5)b.w=w}
}
function elOf(id){return document.querySelector(`.blk[data-id="${CSS.escape(id)}"]`)}
function blk(id){return blocks.find(b=>b.id===id)}
function markSelected(id){document.querySelectorAll('.blk.sel').forEach(n=>n.classList.remove('sel'));
  selected=id;const el=id&&elOf(id);if(el)el.classList.add('sel');syncRibbon()}
function syncRibbon(){const b=selected&&blk(selected);
  $('tSize').textContent=b?b.size.toFixed(1):'–';$('tBold').classList.toggle('on',!!(b&&b.bold));
  if(b)$('tColor').value=b.color||'#000000';
  document.querySelectorAll('[data-al]').forEach(x=>x.classList.toggle('on',!!b&&b.align===x.dataset.al));
  $('tNew').classList.toggle('on',addMode)}

function blockDown(e,b,el){
  if(editing===b.id||e.target.classList.contains('h'))return;
  finishEdit();e.preventDefault();markSelected(b.id);
  const sx=e.clientX,sy=e.clientY,ox=b.x,oy=b.y;let moved=false;
  const mv=ev=>{const dx=(ev.clientX-sx)/SCALE,dy=(ev.clientY-sy)/SCALE;
    if(!moved&&Math.abs(dx)+Math.abs(dy)>1){moved=true;snapshot()}
    if(moved){b.x=ox+dx;b.y=oy+dy;el.style.left=b.x*SCALE+'px';el.style.top=b.y*SCALE+'px'}};
  const up=()=>{removeEventListener('mousemove',mv);removeEventListener('mouseup',up)};
  addEventListener('mousemove',mv);addEventListener('mouseup',up);
}
function resizeDown(e,b,el){
  e.stopPropagation();e.preventDefault();snapshot();
  const sx=e.clientX,sy=e.clientY,ow=b.w,oh=b.h;b.single=false;el.style.width=b.w*SCALE+'px';el.style.minWidth=el.style.maxWidth='';
  const mv=ev=>{b.w=Math.max(20,ow+(ev.clientX-sx)/SCALE);b.h=Math.max(8,oh+(ev.clientY-sy)/SCALE);
    el.style.width=b.w*SCALE+'px';el.style.minHeight=b.h*SCALE+'px'};
  const up=()=>{removeEventListener('mousemove',mv);removeEventListener('mouseup',up)};
  addEventListener('mousemove',mv);addEventListener('mouseup',up);
}
function startEdit(b,el){
  if(editing===b.id)return;finishEdit();snapshot();editing=b.id;markSelected(b.id);
  el.textContent=b.text;el.contentEditable='plaintext-only';
  if(el.contentEditable!=='plaintext-only')el.contentEditable='true';
  el.classList.add('editing');el.focus();
  const r=document.createRange();r.selectNodeContents(el);r.collapse(false);
  const s=getSelection();s.removeAllRanges();s.addRange(r);
}
function finishEdit(){
  if(!editing)return;const b=blk(editing),el=elOf(editing);editing=null;
  if(b&&el){b.text=el.innerText.replace(/\n$/,'');el.contentEditable='false';el.classList.remove('editing');
    const ph=el.offsetHeight/SCALE;if(ph>b.h)b.h=ph;applyStyle(el,b)}
}
function pageClick(e,i,pageEl){
  finishEdit();
  if(!addMode){markSelected(null);return}
  const r=pageEl.getBoundingClientRect();snapshot();
  const ref=blocks.find(b=>!b.deleted&&b.page===i&&b.source!=='ocr')||{size:10,color:'#222222',lineheight:1.2};
  const nb={id:'n'+Date.now(),page:i,source:'new',x:(e.clientX-r.left)/SCALE,y:(e.clientY-r.top)/SCALE,
    w:160,h:ref.size*1.4,text:'Yeni metin',size:ref.size,bold:false,color:ref.color,lineheight:ref.lineheight||1.2,align:'left'};
  blocks.push(nb);addMode=false;renderBlocks();markSelected(nb.id);startEdit(nb,elOf(nb.id));
}
function mutate(fn){const b=selected&&blk(selected);if(!b)return toast('Önce bir metin kutusu seç');
  finishEdit();snapshot();fn(b);applyStyle(elOf(b.id),b);syncRibbon()}

$('tNew').onclick=()=>{addMode=!addMode;syncRibbon();if(addMode)toast('Metin eklemek için sayfada boş bir yere tıkla')};
$('tDel').onclick=()=>{const b=selected&&blk(selected);if(!b)return;finishEdit();snapshot();b.deleted=true;selected=null;renderBlocks()};
$('tCopy').onclick=()=>{const b=selected&&blk(selected);if(!b)return;finishEdit();clipboard=JSON.parse(JSON.stringify(b));toast('Kopyalandı')};
$('tPaste').onclick=()=>{if(!clipboard)return toast('Önce bir kutu kopyala');snapshot();
  const nb={...clipboard,id:'n'+Date.now(),source:'new',bg:null,x:clipboard.x+clipboard.w+8};
  if(nb.x+nb.w>meta.pages[nb.page].w){nb.x=clipboard.x;nb.y=clipboard.y+clipboard.h+4}
  blocks.push(nb);clipboard={...nb};renderBlocks();markSelected(nb.id)};
$('tSmaller').onclick=()=>mutate(b=>b.size=Math.max(4,+(b.size-0.5).toFixed(1)));
$('tBigger').onclick=()=>mutate(b=>b.size=+(b.size+0.5).toFixed(1));
$('tBold').onclick=()=>mutate(b=>b.bold=!b.bold);
$('tColor').oninput=e=>mutate(b=>b.color=e.target.value);
document.querySelectorAll('[data-al]').forEach(x=>x.onclick=()=>mutate(b=>b.align=x.dataset.al));
$('tUndo').onclick=()=>{finishEdit();undo()};
document.addEventListener('keydown',e=>{
  if(editing){if(e.key==='Escape'){finishEdit()}return}
  if(e.target.tagName==='TEXTAREA'||e.target.tagName==='INPUT')return;
  const k=e.key.toLowerCase();
  if((e.ctrlKey||e.metaKey)&&k==='z'){e.preventDefault();undo()}
  else if((e.ctrlKey||e.metaKey)&&k==='c'){$('tCopy').onclick()}
  else if((e.ctrlKey||e.metaKey)&&k==='v'){$('tPaste').onclick()}
  else if(k==='delete'||k==='backspace'){if(selected){e.preventDefault();$('tDel').onclick()}}
  else if(k==='enter'&&selected){e.preventDefault();startEdit(blk(selected),elOf(selected))}
});
document.addEventListener('mousedown',e=>{if(editing&&!e.target.closest('.blk.editing')&&!e.target.closest('.ribbon'))finishEdit()});

$('tExport').onclick=async()=>{
  finishEdit();const btn=$('tExport');btn.disabled=true;btn.textContent='Hazırlanıyor…';
  try{const r=await fetch('/api/export',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({doc_id:DOC,blocks})});
    if(!r.ok){const j=await r.json().catch(()=>({}));throw new Error(j.error||'PDF oluşturulamadı')}
    const size=+r.headers.get('X-PDF-Size')||0;const blob=await r.blob();
    const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='CV.pdf';a.click();
    toast('PDF indirildi ('+(size/1024).toFixed(0)+' KB)');
  }catch(e){toast(e.message)}finally{btn.disabled=false;btn.textContent='PDF indir'}
};

/* ---------------- OCR düzeltme (görüntüye bakarak) ---------------- */
let ocrUndo=null;
async function runOcrFix(auto){
  const ocr=blocks.filter(b=>b.source==='ocr'&&!b.deleted);
  const box=$('ocrArea');
  if(!ocr.length){box.innerHTML='';return}
  if(!meta.ai){box.innerHTML=`<div class="ocr-box">${ocr.length} yazı resimden OCR ile okundu. Harf hatası olabilir;
    yapay zeka düzeltmesi için sunucuda GEMINI_API_KEY gerekli.</div>`;return}
  box.innerHTML='<div class="ocr-box"><span class="spinner"></span>Resimdeki yazılar yapay zeka ile kontrol ediliyor…</div>';
  try{
    const r=await fetch('/api/ocr-fix',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({doc_id:DOC,blocks:ocr.map(b=>({id:b.id,text:b.text,page:b.page,x:b.x,y:b.y,source:b.source}))})});
    const j=await r.json();if(!r.ok)throw new Error(j.error||'Düzeltme başarısız');
    finishEdit();
    if(j.duzeltmeler.length){snapshot();ocrUndo=[]}
    j.duzeltmeler.forEach(f=>{const b=blk(f.block_id);if(!b)return;ocrUndo.push([b.id,b.text]);b.text=f.text;
      const el=elOf(b.id);if(el){applyStyle(el,b);el.classList.remove('flash');void el.offsetWidth;el.classList.add('flash')}});
    box.innerHTML=`<div class="ocr-box">✓ ${ocr.length} OCR yazısı görüntüyle karşılaştırıldı,
      <b>${j.duzeltmeler.length}</b> tanesi düzeltildi.${j.duzeltmeler.length?' <button id="ocrUndo">Düzeltmeleri geri al</button>':''}</div>`;
    if($('ocrUndo'))$('ocrUndo').onclick=()=>{finishEdit();snapshot();(ocrUndo||[]).forEach(([id,t])=>{const b=blk(id);if(b){b.text=t;const el=elOf(id);if(el)applyStyle(el,b)}});
      box.innerHTML='<div class="ocr-box">OCR düzeltmeleri geri alındı. <button id="ocrRe">Tekrar dene</button></div>';$('ocrRe').onclick=()=>runOcrFix(false)};
  }catch(e){
    box.innerHTML=`<div class="ocr-box"><span class="err">OCR düzeltmesi yapılamadı: ${esc(e.message)}</span><br>
      <button id="ocrRe">Tekrar dene</button></div>`;$('ocrRe').onclick=()=>runOcrFix(false);
  }
}

/* ---------------- Yapay zeka paneli ---------------- */
function initAI(){
  const job=JSON.parse(sessionStorage.getItem('job_'+DOC)||'null');
  if(new URLSearchParams(location.search).get('analyze')&&job) runAnalysis(job.url,job.text);
  else renderForm();
}
function renderForm(prefill={},msg=''){
  $('aiArea').innerHTML=`${msg?`<p class="err" style="font-size:13px">${esc(msg)}</p>`:''}
    ${meta.ai?'':'<p class="err" style="font-size:13px">Sunucuda GEMINI_API_KEY tanımlı değil; analiz çalışmaz.</p>'}
    <p class="muted" style="font-size:13px;margin-top:0">İlanı ver, CV'ni ona göre okuyup öneri getireyim.</p>
    <div class="form-row"><input id="aUrl" placeholder="İlan adresi (https://...)" value="${esc(prefill.url||'')}">
    <textarea id="aText" placeholder="…veya ilan metnini yapıştır">${esc(prefill.text||'')}</textarea>
    <button class="primary" id="aGo">Analiz et</button></div>`;
  $('aGo').onclick=()=>{const u=$('aUrl').value.trim(),t=$('aText').value.trim();
    if(!u&&!t)return toast('İlan adresi veya metni gir');sessionStorage.setItem('job_'+DOC,JSON.stringify({url:u,text:t}));runAnalysis(u,t)};
}
async function runAnalysis(url,text){
  finishEdit();
  $('aiArea').innerHTML='<p><span class="spinner"></span>İlan okunuyor ve CV analiz ediliyor… (20-60 sn)</p>';
  try{
    const r=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({doc_id:DOC,job_url:url,job_text:text,blocks:blocks.filter(b=>!b.deleted).map(b=>({id:b.id,text:b.text}))})});
    const j=await r.json();
    if(!r.ok){renderForm({url,text},j.error||'Analiz başarısız');if(j.need_text)document.getElementById('aText').focus();return}
    analysis=j;analysis.oneriler.forEach(s=>s.state='bekliyor');renderAnalysis();
  }catch(e){renderForm({url,text},'Sunucuya ulaşılamadı: '+e.message)}
}
function renderAnalysis(){
  const a=analysis,score=+a.uyum_puani||0;
  const col=score>=70?'var(--ok)':score>=45?'var(--warn)':'var(--bad)';
  const pending=a.oneriler.filter(s=>s.state==='bekliyor'&&s.tur==='degistir').length;
  let h=`<div class="score"><div class="ring" style="border:4px solid ${col};color:${col}">${score}</div>
    <div style="font-size:13px">${esc(a.ozet)}</div></div>`;
  if(a.eksik_anahtar_kelimeler.length)h+=`<div class="muted" style="font-size:12px">İlanda olup CV'nde geçmeyenler</div>
    <div class="chips">${a.eksik_anahtar_kelimeler.map(k=>`<span class="chip">${esc(k)}</span>`).join('')}</div>`;
  h+=`<div style="display:flex;gap:6px;margin-bottom:12px">
    <button id="aAll" ${pending?'':'disabled'}>Tümünü onayla (${pending})</button>
    <button id="aNew">Yeni analiz</button></div>`;
  a.oneriler.forEach(s=>{
    const b=s.block_id&&blk(s.block_id);
    const cls=s.state==='onaylandi'?'done':s.state==='reddedildi'?'rej':'';
    h+=`<div class="sug ${cls}" data-s="${s.id}">
      <div class="tag ${s.tur==='genel'?'gen':''}">${s.tur==='genel'?'Genel tavsiye':'Değişiklik önerisi'}</div>
      ${b?`<div class="old">${esc(s.state==='onaylandi'&&s.prev!==undefined?s.prev:b.text)}</div>`:''}
      ${s.state==='bekliyor'&&s.tur==='degistir'?`<textarea data-edit="${s.id}">${esc(s.onerilen)}</textarea>`
        :`<div style="white-space:pre-wrap;font-size:13px;margin:4px 0">${esc(s.onerilen)}</div>`}
      <div class="why">${esc(s.gerekce)}</div>
      <div class="btns">${s.state!=='bekliyor'?`<span class="muted" style="font-size:12.5px">${s.state==='onaylandi'?'✓ CV\'ye işlendi':'Reddedildi'}</span>
        ${s.state==='onaylandi'&&s.prev!==undefined?`<button data-undo="${s.id}">Geri al</button>`:''}`
        :s.tur==='degistir'?`<button class="ok" data-ok="${s.id}">Onayla</button><button data-no="${s.id}">Reddet</button>`
        :`<button data-add="${s.id}">Metin kutusu olarak ekle</button><button data-no="${s.id}">Kapat</button>`}</div></div>`;
  });
  $('aiArea').innerHTML=h;
  $('aNew').onclick=()=>renderForm(JSON.parse(sessionStorage.getItem('job_'+DOC)||'{}'));
  $('aAll').onclick=()=>{a.oneriler.filter(s=>s.state==='bekliyor'&&s.tur==='degistir').forEach(s=>accept(s,false));renderAnalysis();toast('Tüm öneriler işlendi')};
  document.querySelectorAll('[data-ok]').forEach(x=>x.onclick=()=>{accept(sug(x.dataset.ok),true);renderAnalysis()});
  document.querySelectorAll('[data-no]').forEach(x=>x.onclick=()=>{sug(x.dataset.no).state='reddedildi';renderAnalysis()});
  document.querySelectorAll('[data-undo]').forEach(x=>x.onclick=()=>{const s=sug(x.dataset.undo),b=blk(s.block_id);
    if(b){snapshot();b.text=s.prev;applyStyle(elOf(b.id),b)}s.state='bekliyor';delete s.prev;renderAnalysis()});
  document.querySelectorAll('[data-add]').forEach(x=>x.onclick=()=>{const s=sug(x.dataset.add);
    clipboard={id:'tmp',page:0,source:'new',x:40,y:40,w:220,h:14,text:s.onerilen,size:(blocks.find(b=>!b.deleted)||{size:10}).size,
      bold:false,color:'#222222',lineheight:1.2,align:'left'};
    toast('Metin panoda: "Yapıştır" ile ekleyip istediğin yere sürükle');s.state='onaylandi';renderAnalysis()});
  document.querySelectorAll('[data-edit]').forEach(t=>t.oninput=()=>sug(t.dataset.edit).onerilen=t.value);
  document.querySelectorAll('.sug').forEach(card=>{const s=sug(card.dataset.s);if(!s.block_id)return;
    card.onmouseenter=()=>{const el=elOf(s.block_id);if(el){el.classList.add('hl');el.scrollIntoView({block:'nearest',behavior:'smooth'})}};
    card.onmouseleave=()=>{const el=elOf(s.block_id);if(el)el.classList.remove('hl')}});
}
function sug(id){return analysis.oneriler.find(s=>s.id===id)}
function accept(s,single){
  const b=blk(s.block_id);if(!b||b.deleted){s.state='reddedildi';return}
  if(single)snapshot();else if(!accept._snap){snapshot();accept._snap=true;setTimeout(()=>accept._snap=false)}
  s.prev=b.text;b.text=s.onerilen;s.state='onaylandi';
  const el=elOf(b.id);if(el){applyStyle(el,b);const ph=el.offsetHeight/SCALE;if(ph>b.h)b.h=ph;
    el.classList.remove('flash');void el.offsetWidth;el.classList.add('flash')}
}
load();
</script></body></html>"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
