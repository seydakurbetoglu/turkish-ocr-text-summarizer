[🇹🇷 Türkçe için tıklayın](README.tr.md)

# Turkish OCR + Text Summarization (Tesseract + mBART)

A small pipeline that reads **printed Turkish text from a photo** and produces a short **Turkish summary**: OpenCV preprocessing, Tesseract OCR, rule-based cleaning of the OCR output, and a fine-tuned mBART summarization model.

Course project for Image Processing (Bitlis Eren University, fall 2025).

## Pipeline

1. **Preprocessing (OpenCV)**: images are read with `np.fromfile` + `cv2.imdecode` (so Turkish characters in folder names work on Windows), resized if taller than 2000 px, grayscale, Gaussian blur (5×5), adaptive Gaussian threshold (block size 31, C = 15), morphological opening and closing
2. **OCR**: Tesseract with the Turkish language pack (`--oem 3 --psm 4`)
3. **Cleaning**: lines shorter than 5 characters or with fewer than 60% letters are dropped (the demo script also drops lines without lowercase letters and with at most one space)
4. **Summarization**: a `facebook/mbart-large-cc25` model fine-tuned on the Turkish Wikipedia summarization dataset [`musabg/wikipedia-tr-summarization`](https://huggingface.co/datasets/musabg/wikipedia-tr-summarization) (fine-tuned in Google Colab). Input is truncated to 512 tokens, then beam search (4 beams), summary length 20–120 tokens, `no_repeat_ngram_size=3`, Turkish forced as the output language

## Scripts

| File | What it does |
|---|---|
| `code/ocr_example.py` | OCR + cleaning for one image (set `IMAGE_NAME` at the top) |
| `code/ocr_all_images.py` | OCR + cleaning for every image in `dataset/`, saved to `outputs/texts/` |
| `code/summarize_mbart.py` | summarizes every `outputs/texts/*_clean.txt` into `outputs/summaries/` (needs the model) |
| `code/demo_ocr_summarize.py` | interactive demo: pick an image, see the OCR text and the summary in the terminal (needs the model) |

## Example run

`code/demo_ocr_summarize.py` on the synthetic sample image:

![Demo](screenshots/demo.png)

The OCR text matches the source exactly (a single clean synthetic image, so this is not a benchmark). The summary is fluent but flawed: it repeats "sessizdi" and adds a causal link ("çünkü") that the source never states.

## Data

The original project used 50 photos of paragraphs from a printed novel (taken with a phone). **They are not included** because of copyright. `dataset/sample_paragraph.jpg` is a synthetic image with original text so you can try the OCR scripts. To use your own photos, put `.jpg` files into `dataset/`.

## Model

The fine-tuned model (about 2.4 GB) does **not fit on GitHub and is not included**, and neither is the Colab fine-tuning code. The OCR scripts (`ocr_example.py`, `ocr_all_images.py`) only need Tesseract. For the summarization scripts, fine-tune `facebook/mbart-large-cc25` on the dataset above and place the result in `models/mbart_tr/`.

## Evaluation and limitations

- **No quantitative evaluation was done**: no character or word error rate for the OCR and no ROUGE for the summaries. Everything here is based on looking at examples, and the effect of the preprocessing on OCR quality was not measured against a no-preprocessing baseline.
- **Hallucinations occur.** The model was trained on encyclopedia text, so on literary text it sometimes invents details. In one example the summary called a character an "Italian writer" (*İtalyan yazar*), which the source paragraph never says. Summaries should always be checked against the source.
- The morphological opening and closing use a 1×1 kernel, which leaves the image unchanged, so that step has no effect.
- The cleaning rules are applied slightly differently in the demo script and in the batch script (`ocr_all_images.py`), so a noisy first line can survive in the batch output.
- The scripts assume Tesseract is installed at `C:\Program Files\Tesseract-OCR\tesseract.exe`; change `tesseract_cmd` otherwise.

## Getting started

1. Install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) **with the Turkish language pack (`tur`)**.
2. Install the dependencies (developed with Python 3.10; versions are pinned in `requirements.txt`):

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

3. Run the OCR on the sample image:

```bash
cd code
python ocr_example.py
```

## AI usage

AI assistants were used to help write this documentation.
