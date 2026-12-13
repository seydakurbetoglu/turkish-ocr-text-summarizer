import cv2
import pytesseract
import numpy as np
from pathlib import Path

# --- 1) Tesseract exe yolu ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# --- 2) Klasör yolları ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT_DIR / "dataset"
OUTPUT_DIR = ROOT_DIR / "outputs" / "texts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_NAME = "sample_paragraph.jpg"
IMAGE_PATH = DATASET_DIR / IMAGE_NAME

print(f"Görüntü yolu: {IMAGE_PATH}")

# --- 3) Görüntüyü oku ---
# cv2.imread cannot open paths with non-ASCII characters (e.g. "ı", "ş", "ü") on Windows,
# so the file is read with numpy and decoded with OpenCV instead.
img = cv2.imdecode(np.fromfile(str(IMAGE_PATH), dtype=np.uint8), cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError(f"Görüntü okunamadı: {IMAGE_PATH}")

# Büyük görselleri küçült
max_height = 2000
if img.shape[0] > max_height:
    scale = max_height / img.shape[0]
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

# --- 4) Önişleme ---
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0)

th = cv2.adaptiveThreshold(
    gray, 255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,
    15
)

kernel = np.ones((1, 1), np.uint8)
th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)

# --- 5) OCR ---
custom_config = r"--oem 3 --psm 4"
raw_text = pytesseract.image_to_string(th, lang="tur", config=custom_config)

# --- 6) Gelişmiş temizlik filtresi ---
clean_lines = []
for line in raw_text.splitlines():
    line = line.strip()
    if not line:
        continue

    # Harf yüzdesi çok düşükse at
    letters = sum(c.isalpha() for c in line)
    if letters < len(line) * 0.60:
        continue

    # 3 karakterden kısa saçma satırlar → at
    if len(line) < 5:
        continue

    clean_lines.append(line)

clean_text = "\n".join(clean_lines)

# --- 7) Tek çıktı: temiz metin ---
print("\n--- Temiz Metin ---")
print(clean_text)

# --- 8) Kaydet ---
output_txt_path = OUTPUT_DIR / (IMAGE_PATH.stem + "_clean.txt")
with open(output_txt_path, "w", encoding="utf-8") as f:
    f.write(clean_text)

print(f"\nTemiz metin kaydedildi: {output_txt_path}")
