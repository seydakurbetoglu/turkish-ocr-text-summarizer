import cv2
import textwrap
import pytesseract
import numpy as np
import torch
from pathlib import Path
from transformers import MBartForConditionalGeneration, MBartTokenizerFast

# --- Yol tanımları ---
ROOT_DIR = Path(__file__).resolve().parent.parent  # ..\GoruntuIslemeProje
DATASET_DIR = ROOT_DIR / "dataset"
MODEL_DIR = ROOT_DIR / "models" / "mbart_tr"

# --- Tesseract yolu (kendi sistemine göre) ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# --- mBART modelini ve tokenizer'ı yükle ---
tokenizer = MBartTokenizerFast.from_pretrained(MODEL_DIR)
model = MBartForConditionalGeneration.from_pretrained(MODEL_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


def ocr_image_to_text(image_path: Path) -> str:
    """Verilen görüntüden temiz metin çıkar (OCR + önişleme)."""
    print(f"\n[+] Seçilen görüntü: {image_path.name}")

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
        gray,
        255,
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

        # 3 karakterden kısa veya anlamsız satırları at
        if len(line) < 5:
            continue

        lowercase_letters = sum(c.islower() for c in line)
        spaces = line.count(" ")
        if lowercase_letters == 0 and spaces <= 1:
            # öCLuıV A e gibi satırları at
            continue

        clean_lines.append(line)

    clean_text = "\n".join(clean_lines)
    return clean_text


def summarize(text: str, max_new_tokens: int = 60) -> str:
    """Eğitilmiş mBART modeliyle Türkçe özet üretir."""
    tokenizer.src_lang = "tr_TR"
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    forced_bos_id = tokenizer.lang_code_to_id["tr_TR"]

    summary_ids = model.generate(
        **inputs,
        max_length=120,
        min_length=20,
        num_beams=4,
        no_repeat_ngram_size=3,
        length_penalty=1.0,
        early_stopping=True,
        forced_bos_token_id=forced_bos_id,
    )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


def choose_image() -> Path:
    """Dataset klasöründeki görüntülerden birini seçtir."""
    images = sorted(list(DATASET_DIR.glob("*.jpg")) + list(DATASET_DIR.glob("*.jpeg")))

    if not images:
        raise FileNotFoundError(f"{DATASET_DIR} içinde .jpg/.jpeg dosyası bulunamadı.")

    print("Dataset'teki görüntüler:")
    for i, img in enumerate(images, start=1):
        print(f"{i:2d}) {img.name}")

    while True:
        try:
            choice = int(input("\nÖzetlenecek görüntünün numarasını gir (1-{}): ".format(len(images))))
            if 1 <= choice <= len(images):
                return images[choice - 1]
            else:
                print("Geçersiz seçim, tekrar dene.")
        except ValueError:
            print("Lütfen sayı gir.")


if __name__ == "__main__":
    try:
        image_path = choose_image()

        # 1) OCR ile metin çıkar
        text = ocr_image_to_text(image_path)

        print("\n### OCR Metni ###")
        print(text)

        # 2) mBART ile özetle
        summary = summarize(text)

        print("\n### Özet ###")
        wrapped_summary = textwrap.fill(summary, width=80)  # 80 karakterde satır kır
        print(wrapped_summary)

    except Exception as e:
        print(f"Hata: {e}")
