import cv2
import pytesseract
import numpy as np
from pathlib import Path

# --- 1) Tesseract exe yolu ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# --- 2) Klasör yolları ---
ROOT_DIR = Path(__file__).resolve().parent.parent  # ..\GoruntuIslemeProje
DATASET_DIR = ROOT_DIR / "dataset"
OUTPUT_DIR = ROOT_DIR / "outputs" / "texts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- 3) Tek bir görüntüyü işleyen fonksiyon ---
def ocr_clean_image(image_path: Path) -> Path:
    print(f"\n[+] İşleniyor: {image_path.name}")

    # cv2.imread cannot open paths with non-ASCII characters (e.g. "ı", "ş", "ü") on Windows,
    # so the file is read with numpy and decoded with OpenCV instead.
    img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {image_path}")

    # Büyük görselleri biraz küçült
    max_height = 2000
    if img.shape[0] > max_height:
        scale = max_height / img.shape[0]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    # Gri + blur
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptif threshold
    th = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15
    )

    # Morfolojik gürültü temizliği
    kernel = np.ones((1, 1), np.uint8)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel)

    # OCR
    custom_config = r"--oem 3 --psm 4"
    raw_text = pytesseract.image_to_string(th, lang="tur", config=custom_config)

    # Satır temizleme
    clean_lines = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue

        # Harf oranı düşükse at
        letters = sum(c.isalpha() for c in line)
        if letters < len(line) * 0.60:
            continue

        # Çok kısa satırları at
        if len(line) < 5:
            continue

        clean_lines.append(line)

    clean_text = "\n".join(clean_lines)

    # Çıktı dosya yolu
    output_txt_path = OUTPUT_DIR / (image_path.stem + "_clean.txt")
    with open(output_txt_path, "w", encoding="utf-8") as f:
        f.write(clean_text)

    print(f"[✓] Kaydedildi: {output_txt_path.name}")
    return output_txt_path

# --- 4) Ana fonksiyon: dataset klasöründeki tüm görselleri tara ---
def main():
    exts = [".jpg", ".jpeg", ".png"]
    image_paths = [p for p in DATASET_DIR.iterdir() if p.suffix.lower() in exts]

    if not image_paths:
        print(f"Uyarı: '{DATASET_DIR}' içinde .jpg/.jpeg/.png dosyası bulunamadı.")
        return

    print(f"Toplam {len(image_paths)} görüntü bulundu.\n")

    for img_path in sorted(image_paths):
        try:
            ocr_clean_image(img_path)
        except Exception as e:
            print(f"[!] Hata ({img_path.name}): {e}")

    print("\nTüm görüntülerin işlenmesi tamamlandı.")

if __name__ == "__main__":
    main()
