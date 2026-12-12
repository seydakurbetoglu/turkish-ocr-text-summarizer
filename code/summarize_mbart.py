from pathlib import Path
from transformers import MBartForConditionalGeneration, MBartTokenizerFast
import torch

# Proje kök dizini: ..\GoruntuIslemeProje
ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models" / "mbart_tr"

# Modeli ve tokenizer'ı yükle
tokenizer = MBartTokenizerFast.from_pretrained(MODEL_DIR)
model = MBartForConditionalGeneration.from_pretrained(MODEL_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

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


if __name__ == "__main__":
    texts_dir = ROOT_DIR / "outputs" / "texts"
    summaries_dir = ROOT_DIR / "outputs" / "summaries"
    summaries_dir.mkdir(parents=True, exist_ok=True)

    txt_files = sorted(texts_dir.glob("*_clean.txt"))

    if not txt_files:
        print(f"{texts_dir} içinde *_clean.txt dosyası bulunamadı.")
    else:
        print(f"Toplam {len(txt_files)} metin bulundu.\n")

    for txt_path in txt_files:
        print(f"[+] Özetleniyor: {txt_path.name}")

        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()

        summary = summarize(text)

        # Özet dosya adını oluştur
        out_name = txt_path.stem + "_summary.txt"   # örn: IMG_E5134_clean_summary.txt
        out_path = summaries_dir / out_name

        with open(out_path, "w", encoding="utf-8") as f:
            f.write(summary)

        print(f"[✓] Kaydedildi: {out_path.name}")

    print("\nTüm metinlerin özetlenmesi tamamlandı.")
