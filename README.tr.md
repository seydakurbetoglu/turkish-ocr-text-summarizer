[🇬🇧 English version](README.md)

# Türkçe OCR + Metin Özetleme (Tesseract + mBART)

**Basılı Türkçe metnin fotoğrafını** okuyup kısa bir **Türkçe özet** üreten küçük bir hat: OpenCV ile ön işleme, Tesseract OCR, OCR çıktısının kural tabanlı temizlenmesi ve fine-tune edilmiş mBART özetleme modeli.

Görüntü İşleme dersi projesi (Bitlis Eren Üniversitesi, 2025 güz).

## İş akışı

1. **Ön işleme (OpenCV)**: görseller `np.fromfile` + `cv2.imdecode` ile okunur (Windows'ta klasör adlarındaki Türkçe karakterler sorun çıkarmasın diye), 2000 piksel yükseklikten büyükse küçültme, gri tonlama, Gaussian blur (5×5), adaptif Gaussian eşikleme (blok boyutu 31, C = 15), morfolojik açma ve kapama
2. **OCR**: Türkçe dil paketiyle Tesseract (`--oem 3 --psm 4`)
3. **Temizleme**: 5 karakterden kısa ya da harf oranı %60'ın altındaki satırlar atılır (demo betiği ayrıca küçük harf içermeyen ve en fazla bir boşluk içeren satırları da atar)
4. **Özetleme**: Türkçe Wikipedia özetleme veri seti [`musabg/wikipedia-tr-summarization`](https://huggingface.co/datasets/musabg/wikipedia-tr-summarization) ile fine-tune edilmiş bir `facebook/mbart-large-cc25` modeli (Google Colab'da). Girdi 512 token'a kırpılır, ışın araması (4 ışın), özet uzunluğu 20–120 token, `no_repeat_ngram_size=3`, çıktı dili Türkçe olarak sabitlenir

## Betikler

| Dosya | Ne yapar |
|---|---|
| `code/ocr_example.py` | tek bir görsel için OCR + temizleme (en üstteki `IMAGE_NAME` değiştirilir) |
| `code/ocr_all_images.py` | `dataset/` içindeki tüm görseller için OCR + temizleme, çıktı `outputs/texts/` |
| `code/summarize_mbart.py` | tüm `outputs/texts/*_clean.txt` dosyalarını özetleyip `outputs/summaries/` altına yazar (model gerekir) |
| `code/demo_ocr_summarize.py` | etkileşimli demo: görsel seç, OCR metnini ve özeti terminalde gör (model gerekir) |

## Örnek çalıştırma

Yapay örnek görselde `code/demo_ocr_summarize.py`:

![Demo](screenshots/demo.png)

OCR metni kaynakla birebir aynı çıktı (tek ve temiz bir yapay görsel olduğu için bu bir kıyaslama değildir). Özet akıcı ama hatalı: "sessizdi" kelimesini tekrarlıyor ve kaynakta olmayan bir neden-sonuç bağı ("çünkü") ekliyor.

## Veri

Orijinal projede basılı bir romandan 50 paragrafın telefonla çekilmiş fotoğrafları kullanıldı. Telif nedeniyle **depoda yok**. `dataset/sample_paragraph.jpg`, OCR betiklerini denemek için özgün metin içeren yapay bir görseldir. Kendi fotoğraflarınızı kullanmak için `.jpg` dosyalarını `dataset/` içine koyun.

## Model

Fine-tune edilmiş model (yaklaşık 2,4 GB) GitHub'a sığmadığı için **depoda yok**, Colab'daki fine-tuning kodu da yok. OCR betikleri (`ocr_example.py`, `ocr_all_images.py`) yalnızca Tesseract'a ihtiyaç duyar. Özetleme betikleri için `facebook/mbart-large-cc25` modelini yukarıdaki veri setiyle fine-tune edip sonucu `models/mbart_tr/` içine koyun.

## Değerlendirme ve sınırlılıklar

- **Nicel bir değerlendirme yapılmadı**: OCR için karakter / kelime hata oranı, özetler için ROUGE yok. Buradaki her şey örneklere bakmaya dayanıyor; ön işlemenin OCR kalitesine etkisi, ön işlemesiz bir karşılaştırmayla ölçülmedi.
- **Halüsinasyon oluyor.** Model ansiklopedi metniyle eğitildiği için edebi metinlerde bazen olmayan ayrıntılar uyduruyor. Bir örnekte özet, bir karaktere "İtalyan yazar" demişti, oysa kaynak paragrafta böyle bir şey geçmiyordu. Özetler her zaman kaynakla karşılaştırılarak kontrol edilmeli.
- Morfolojik açma ve kapama 1×1 çekirdekle yapılıyor; bu, görüntüyü değiştirmez, yani o adımın etkisi yok.
- Temizleme kuralları demo betiğinde ve toplu betikte (`ocr_all_images.py`) biraz farklı uygulanıyor; bu yüzden toplu çıktıda gürültülü bir ilk satır kalabiliyor.
- Betikler Tesseract'ın `C:\Program Files\Tesseract-OCR\tesseract.exe` yolunda kurulu olduğunu varsayar; değilse `tesseract_cmd` değerini değiştirin.

## Kurulum

1. [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) kurun, **Türkçe dil paketini (`tur`) mutlaka ekleyin**.
2. Bağımlılıkları yükleyin (Python 3.10 ile geliştirildi; sürümler `requirements.txt` içinde sabit):

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

3. Örnek görselde OCR'ı çalıştırın:

```bash
cd code
python ocr_example.py
```

## Yapay zeka kullanımı

Bu dokümantasyonun yazımında yapay zeka asistanlarından yararlanılmıştır.
