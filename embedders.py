"""Embedding providers. Pick one per collection: vectors from different models can't be compared.

Every embedder has:
    name                      stored with each record, so a collection can't silently mix models
    multimodal                True if it can embed images into the same space as text
    min_score                 default similarity cutoff; each model scores on its own scale
    embed_texts(texts, query) -> list of vectors (query=True for search questions)
    embed_images(urls)        -> list of vectors, from base64 data URLs (multimodal only)
"""
import json
import os
import time
import urllib.error
import urllib.request
from typing import List

from openai import OpenAI

Vector = List[float]


def post_json(url: str, body: dict, headers: dict, attempts: int = 4) -> dict:
    """POSTs JSON, retrying rate limits (429), server errors (5xx) and network errors with backoff."""
    req = urllib.request.Request(url, json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if (e.code != 429 and e.code < 500) or attempt == attempts - 1:
                raise RuntimeError(f"{url} returned {e.code}: {e.read().decode(errors='replace')[:500]}") from None
        except urllib.error.URLError:
            if attempt == attempts - 1:
                raise
        time.sleep(2 ** attempt)  # 1, 2, 4 seconds


def _key(env: str) -> str:
    key = os.environ.get(env)
    if not key:
        raise EnvironmentError(f"{env} is not set. Add it to your .env file or export it.")
    return key


class OpenAIEmbedder:
    """Text only. Images are found through the description the chat model writes for them."""
    multimodal = False
    # ponytail: measured on a small live test: true matches 0.46-0.63, unrelated questions up to 0.36
    min_score = 0.40

    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self.name = f"openai/{model}"
        self._client = None

    def embed_texts(self, texts: List[str], query: bool = False) -> List[Vector]:
        self._client = self._client or OpenAI(max_retries=3)
        vectors = []
        for i in range(0, len(texts), 256):
            resp = self._client.embeddings.create(model=self.model, input=texts[i:i + 256])
            vectors += [d.embedding for d in resp.data]
        return vectors


class CohereEmbedder:
    """Cohere Embed: text and images in one space. Needs COHERE_API_KEY."""
    multimodal = True
    # ponytail: measured on a small live test: true matches scored 0.19-0.56, clear junk 0.10-0.16,
    # but loosely related text reached 0.26, so this only drops obvious junk; the answer model judges the rest
    min_score = 0.15
    URL = "https://api.cohere.com/v2/embed"

    def __init__(self, model: str = "embed-v4.0"):
        self.model = model
        self.name = f"cohere/{model}"

    def _embed(self, **body) -> List[Vector]:
        body = {"model": self.model, "embedding_types": ["float"], **body}
        auth = {"Authorization": f"Bearer {_key('COHERE_API_KEY')}"}
        return post_json(self.URL, body, auth)["embeddings"]["float"]

    def embed_texts(self, texts: List[str], query: bool = False) -> List[Vector]:
        input_type = "search_query" if query else "search_document"
        return [v for i in range(0, len(texts), 96)  # API limit: 96 texts per call
                for v in self._embed(texts=texts[i:i + 96], input_type=input_type)]

    def embed_images(self, urls: List[str]) -> List[Vector]:
        # ponytail: one image per call keeps us under the 20MB request cap; batch if indexing many photos gets slow
        return [v for url in urls for v in self._embed(images=[url], input_type="image")]


class GeminiEmbedder:
    """Google Gemini Embedding 2: text and images in one space. Needs GEMINI_API_KEY."""
    multimodal = True
    # ponytail: measured on a small live test: scores bunch together (true matches 0.60-0.76,
    # unrelated questions 0.51-0.61), so this only drops obvious junk; the answer model judges the rest
    min_score = 0.56
    BATCH = 100

    def __init__(self, model: str = "gemini-embedding-2"):
        self.model = model
        self.name = f"gemini/{model}"
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"

    def _embed(self, parts: List[dict]) -> List[Vector]:
        # One request per item: several parts inside one request would be merged into a single vector.
        vectors = []
        for i in range(0, len(parts), self.BATCH):
            body = {"requests": [{"model": f"models/{self.model}", "content": {"parts": [p]}}
                                 for p in parts[i:i + self.BATCH]]}
            resp = post_json(self.url, body, {"x-goog-api-key": _key("GEMINI_API_KEY")})
            vectors += [e["values"] for e in resp["embeddings"]]
        return vectors

    def embed_texts(self, texts: List[str], query: bool = False) -> List[Vector]:
        # This model has no task_type field; the docs ask for these prefixes instead.
        # Measured: without them, text queries stop finding images.
        prefix = "task: search result | query: " if query else "title: none | text: "
        return self._embed([{"text": prefix + t} for t in texts])

    def embed_images(self, urls: List[str]) -> List[Vector]:
        parts = []
        for url in urls:  # "data:image/jpeg;base64,<data>"
            header, data = url.split(",", 1)
            parts.append({"inline_data": {"mime_type": header[5:].split(";")[0], "data": data}})
        return self._embed(parts)
