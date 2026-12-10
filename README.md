# Siftly

[![tests](https://github.com/itsmesherry/siftly/actions/workflows/tests.yml/badge.svg)](https://github.com/itsmesherry/siftly/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

Ask questions about a pile of PDFs, spreadsheets, text files and images, and get answers that tell you which file they came from.

Siftly is a small Python library for multimodal RAG (retrieval-augmented generation). It indexes your files into a local Milvus Lite database, finds the passages and images that match a question, and has an OpenAI model answer from them with citations.

```python
from siftly import Siftly

siftly = Siftly()
siftly.add_document("docs", "contracts/warehouse-lease.pdf")
siftly.add_document("docs", "receipts/cafe.jpg")

answer = siftly.query("docs", "When does the warehouse lease renew?")
print(answer.text)     # The lease renews on 1 March 2027 [1].
print(answer.sources)  # ['/home/me/contracts/warehouse-lease.pdf']
```

## Features

- Works with PDFs (scanned pages are OCR'd), `.txt` and `.md`, CSV and Excel (every sheet), and PNG, JPEG, GIF, WebP, BMP and TIFF images.
- Answers cite their sources. `answer.sources` lists the files the answer actually used.
- Images can be embedded directly with Cohere or Gemini multimodal embeddings, or described by the chat model and embedded as text with OpenAI.
- The index is a single local `.db` file. Adding a file again replaces the old copy.
- Document text is passed to the model as data, so a file can't give it instructions.

## Installation

Siftly needs Python 3.11 or newer and an OpenAI API key.

```bash
pip install git+https://github.com/itsmesherry/siftly.git
```

Put your keys in a `.env` file in the folder you run your code from, or set them as environment variables:

```
OPENAI_API_KEY=...
COHERE_API_KEY=...   # only if you use CohereEmbedder
GEMINI_API_KEY=...   # only if you use GeminiEmbedder
```

For text inside images and scanned PDFs, install Tesseract. Siftly still runs without it and skips OCR.

```bash
brew install tesseract                  # macOS
sudo apt install tesseract-ocr          # Debian / Ubuntu
```

On Windows, use the [UB Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) and add it to your `PATH`.

## Usage

```python
from siftly import Siftly

siftly = Siftly()  # index lives in instance/siftly.db

siftly.add_document("docs", "reports/q3.pdf")
siftly.add_document("docs", "sales.xlsx")

answer = siftly.query("docs", "What was revenue in Q3?")
print(answer)          # the answer followed by its sources
answer.hits            # every passage retrieved, with score and location (e.g. "page 4")

siftly.search("docs", "Q3 revenue")    # retrieval only, no model call
siftly.remove_document("docs", "sales.xlsx")
siftly.delete_collection("docs")
```

A collection is just a name. Use one per project, or one per set of files you want to search together.

## Choosing an embedder

The default is OpenAI's `text-embedding-3-small`. You can swap it per collection:

```python
from siftly import CohereEmbedder, GeminiEmbedder

siftly = Siftly(embedder=CohereEmbedder())
```

| Embedder | Model | Images | Key |
|---|---|---|---|
| `OpenAIEmbedder` (default) | `text-embedding-3-small` | Described by the chat model, then embedded as text | `OPENAI_API_KEY` |
| `CohereEmbedder` | `embed-v4.0` | Embedded directly | `COHERE_API_KEY` |
| `GeminiEmbedder` | `gemini-embedding-2` | Embedded directly | `GEMINI_API_KEY` |

A collection remembers which embedder built it, and Siftly raises an error if you query it with a different one, since vectors from different models can't be compared.

Answers always come from OpenAI (`gpt-4o-mini` by default, change it with `chat_model=`). When an image matches a question, the model is shown the image itself.

In a small test with text files and images, OpenAI's describe-then-embed approach ranked results most accurately. Cohere and Gemini save a model call per image and handle visual content that's hard to describe in words. Try them on your own files before picking one.

## How it works

When you add a file, Siftly extracts its text section by section (page, sheet or rows), splits it into overlapping passages of about 1,500 characters, and embeds each one. It also stores one short description of the whole file, or with a multimodal embedder, the image itself. Everything goes into Milvus Lite with the file path and location.

When you ask a question, it embeds the question, takes the closest matches, and drops anything below `min_score`. If nothing is left it says so without calling the model. Otherwise the model answers from those passages only and cites them as `[1]`, `[2]`, which is how `answer.sources` is built.

## Limitations

- Questions that need arithmetic across a whole spreadsheet ("total revenue for 2024") aren't reliable. Siftly retrieves rows; it doesn't run queries.
- `min_score` only filters out obvious noise. Each embedder has its own default (OpenAI 0.40, Cohere 0.15, Gemini 0.56) because they score on different scales. Raise it if unrelated files show up, lower it if relevant ones go missing.
- File contents are sent to OpenAI, and to Cohere or Google if you use their embedders. Don't index anything you wouldn't send to those services.

## Running the tests

```bash
git clone https://github.com/itsmesherry/siftly.git
cd siftly
pip install -e .
python test_siftly.py
```

The tests run offline. They use real file parsing and a real Milvus Lite database, with stand-ins for the embedding and chat APIs.

## License

[MIT](LICENSE)
