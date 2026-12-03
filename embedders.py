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
import urllib.error
import urllib.request
from typing import List

from openai import OpenAI

Vector = List[float]


def post_json(url: str, body: dict, api_key: str) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), method="POST", headers={
        "Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url} returned {e.code}: {e.read().decode(errors='replace')[:500]}") from None


def _key(env: str) -> str:
    key = os.environ.get(env)
    if not key:
        raise EnvironmentError(f"{env} is not set. Add it to your .env file or export it.")
    return key


class OpenAIEmbedder:
    """Text only. Images are found through the description the chat model writes for them."""
    multimodal = False
    min_score = 0.25  # ponytail: estimated, not yet measured on live data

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

    def embed_images(self, urls: List[str]) -> List[Vector]:
        raise NotImplementedError("OpenAI embeddings are text only")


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
        self.post = post_json  # swapped out in tests

    def _embed(self, **body) -> List[Vector]:
        body = {"model": self.model, "embedding_types": ["float"], **body}
        return self.post(self.URL, body, _key("COHERE_API_KEY"))["embeddings"]["float"]

    def embed_texts(self, texts: List[str], query: bool = False) -> List[Vector]:
        input_type = "search_query" if query else "search_document"
        return [v for i in range(0, len(texts), 96)  # API limit: 96 texts per call
                for v in self._embed(texts=texts[i:i + 96], input_type=input_type)]

    def embed_images(self, urls: List[str]) -> List[Vector]:
        # ponytail: one image per call keeps us under the 20MB request cap; batch if indexing many photos gets slow
        return [v for url in urls for v in self._embed(images=[url], input_type="image")]
