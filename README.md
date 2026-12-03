# Siftly

## Description

**Siftly** is an AI-powered tool designed to query and retrieve relevant documents across various file formats, including PDFs, text files, CSVs, Excel spreadsheets, and images.

### Supported Document Formats

- **PDF** (`.pdf`), including scanned pages (OCR)
- **Text** (`.txt`, `.md`)
- **Spreadsheets** (`.csv`, `.xlsx`, every sheet)
- **Images** (`.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.bmp`, `.tiff`)

## Motivation

Embedding images and text in one space (e.g. CLIP) gives poor similarity scores across the two. Siftly turns everything into text first, so one text index serves every file type.

## How it works

**Indexing** (`add_document`):

1. The file is parsed into sections that remember where they came from (`page 3`, `sheet 'Q3' rows 51-100`). PDF pages with no text layer are rendered and OCR'd.
2. Sections are split into ~1,500-character passages with overlap.
3. The model writes a short, factual description of the whole file. For images it looks at the picture itself; this is what makes photos findable.
4. The passages and the description are embedded (`text-embedding-3-small`) and stored in a local Milvus Lite database. Adding a file again replaces its old entries.

**Answering** (`query`):

1. The question is embedded and the closest passages are found.
2. Passages scoring below `min_score` are dropped. If none are left, Siftly says so without calling the model.
3. The model answers from the remaining passages only, citing them as `[1]`, `[2]`. Document text is passed as untrusted data, never as instructions.
4. You get an `Answer` with `.text`, `.sources` (file paths, best first) and `.hits` (the passages used, with scores and locations).

## Limits

- Questions that need arithmetic over a whole spreadsheet ("total revenue for 2024") aren't reliable: Siftly retrieves rows, it doesn't run queries.
- `min_score` (default 0.25) is a tuning knob. Raise it if unrelated files show up, lower it if relevant ones are missed.
- File contents are sent to OpenAI to be described and embedded. Don't index secrets.

## Prerequisites

- **Python** 3.9+
- **Tesseract OCR** (optional: text in images and scanned PDFs; skipped if not installed)
- **OpenAI API key**

### Install Tesseract

**macOS:**

```bash
brew install tesseract
```

**Ubuntu/Debian:**

```bash
sudo apt update
sudo apt install tesseract-ocr libtesseract-dev
```

**Windows:**

Download the installer from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) and add it to your PATH.

### Set up your OpenAI API key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-api-key-here
```

Or export it directly:

```bash
export OPENAI_API_KEY=your-api-key-here
```

### Install Python dependencies

```bash
pip install -r requirements.txt
```

## Usage

```python
from siftly import Siftly

siftly = Siftly()  # stores its index in instance/siftly.db

siftly.add_document("my_docs", "path/to/report.pdf")
siftly.add_document("my_docs", "path/to/receipt.jpg")

answer = siftly.query("my_docs", "What is the revenue?")
print(answer)          # the answer, then its sources
answer.sources         # ['/abs/path/to/report.pdf']
answer.hits            # passages used, with score and location

siftly.remove_document("my_docs", "path/to/receipt.jpg")
siftly.delete_collection("my_docs")
```

## Tests

```bash
python test_siftly.py
```

Runs offline: real parsing and a real Milvus Lite database, with fake embeddings and model replies.
