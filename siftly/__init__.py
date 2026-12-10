"""Siftly: ask questions across your PDFs, text files, spreadsheets and images."""
import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from dotenv import find_dotenv, load_dotenv
from openai import OpenAI
from pymilvus import MilvusClient

from .embedders import CohereEmbedder, GeminiEmbedder, OpenAIEmbedder
from .parser import ParsedFile, parse
from .prompts import ANSWER_PROMPT, DESCRIBE_PROMPT

load_dotenv(find_dotenv(usecwd=True))  # the caller's .env, not one next to the installed package
logger = logging.getLogger(__name__)

CHUNK_CHARS = 1500
CHUNK_OVERLAP = 200
DESCRIBE_INPUT_CHARS = 6000
LEGACY_EMBEDDER = "openai/text-embedding-3-small"


@dataclass
class Answer:
    text: str
    sources: List[str]                                   # files the answer cites, in citation order
    hits: List[Dict] = field(default_factory=list)       # the passages the answer was built from

    def __str__(self) -> str:
        if not self.sources:
            return self.text
        return self.text + "\n\nSources:\n" + "\n".join(f"- {s}" for s in self.sources)


def chunk(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Splits text into overlapping pieces of about `size` characters, breaking at whitespace."""
    text = text.strip()
    pieces, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            end = cut if cut != -1 else end
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return [p for p in pieces if p]


def cited_indexes(text: str) -> List[int]:
    """Citation numbers in order: "[2][3]", "[1, 3]" and "[1-3]" all count."""
    found = []
    for group in re.findall(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]", text):
        for part in group.split(","):
            nums = [int(n) for n in re.findall(r"\d+", part)]
            a, b = nums[0], nums[-1]  # "3" or a range "1-3"
            found += range(a, b + 1) if 0 <= b - a < 100 else [a, b]
    return found


def _attr(value: str) -> str:
    return value.replace('"', "'").replace("<", "(").replace(">", ")")


def _untag(text: str) -> str:
    """Stops file text from closing or opening a <document> block in the prompt."""
    return re.sub(r"<(/?)(document)", r"<\1_\2", text, flags=re.IGNORECASE)


def _doc_id(path: str) -> str:
    return hashlib.sha1(path.encode()).hexdigest()[:16]


class Siftly:
    """
    Indexes files into a local Milvus Lite database and answers questions about them.

    Each file is stored as its text split into passages. Images are embedded directly
    when the embedder is multimodal (e.g. CohereEmbedder); otherwise the chat model
    writes a description that is embedded instead. A question retrieves the closest
    records, drops those below `min_score`, and the chat model answers from what is
    left (images included), citing them.

    Example:
        siftly = Siftly()                              # OpenAI, text only
        siftly = Siftly(embedder=CohereEmbedder())     # text + images in one space
        siftly.add_document("my_docs", "report.pdf")
        answer = siftly.query("my_docs", "What was revenue in Q3?")
        print(answer.text, answer.sources)
    """

    def __init__(
        self,
        db_path: str = "instance/siftly.db",
        chat_model: str = "gpt-4o-mini",
        embedder=None,
        min_score: Optional[float] = None,  # default: the embedder's own cutoff
    ):
        if not db_path.endswith(".db"):
            raise ValueError(f"db_path must end in .db (Milvus Lite requires it), got '{db_path}'")
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.db = MilvusClient(db_path)
        self.chat_model = chat_model
        self.embedder = embedder or OpenAIEmbedder()
        self.min_score = self.embedder.min_score if min_score is None else min_score
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(max_retries=3)  # reads OPENAI_API_KEY and raises clearly if missing
        return self._client

    def _chat(self, messages: List[Dict]) -> str:
        resp = self.client.chat.completions.create(model=self.chat_model, messages=messages)
        return resp.choices[0].message.content or ""

    def _check_embedder(self, collection: str) -> bool:
        """True if the collection exists. Raises if it was built with a different embedder."""
        if not self.db.has_collection(collection):
            return False
        self.db.load_collection(collection)  # collections from an earlier run start unloaded; reloading is a no-op
        rows = self.db.query(collection, filter='doc_id != ""', limit=1, output_fields=["embedder"])
        # Records written before embedders were pluggable carry no name; they used OpenAI's default.
        built_with = rows[0].get("embedder") or LEGACY_EMBEDDER if rows else None
        if built_with and built_with != self.embedder.name:
            raise ValueError(f"Collection '{collection}' was built with {built_with}, "
                             f"not {self.embedder.name}. Use that embedder or a new collection.")
        return True

    def _check_vector_dimension(self, collection: str, vectors: List[List[float]]) -> None:
        """Raise a clear error when vectors do not match the collection's dimension."""
        fields = self.db.describe_collection(collection)["fields"]
        vector_field = next(field for field in fields if field["name"] == "vector")
        dimension = int(vector_field["params"]["dim"])
        for vector in vectors:
            if len(vector) != dimension:
                raise ValueError(f"Collection '{collection}' expects vectors of dimension {dimension}, "
                                 f"but {self.embedder.name} produced one of dimension {len(vector)}. "
                                 "Use a compatible embedder or a new collection.")

    # --- indexing ---

    def _describe(self, parsed: ParsedFile, name: str) -> Optional[str]:
        text = "\n\n".join(t for _, t in parsed.sections)[:DESCRIBE_INPUT_CHARS]
        if parsed.image_url:
            content = [{"type": "text", "text": f"File name: {name}\nText found by OCR:\n{text or '(none)'}"},
                       {"type": "image_url", "image_url": {"url": parsed.image_url}}]
        elif text:
            content = f"File name: {name}\n\n{text}"
        else:
            return None
        return self._chat([{"role": "system", "content": DESCRIBE_PROMPT}, {"role": "user", "content": content}])

    def add_document(self, collection: str, path: str) -> int:
        """
        Indexes a file, replacing any earlier copy of it. Returns how many records were stored.
        Raises ValueError for unsupported files, files with no readable content, or incompatible embedders.
        """
        path = os.path.abspath(path)
        name = os.path.basename(path)
        parsed = parse(path)
        for warning in parsed.warnings:
            logger.warning("%s: %s", name, warning)
        exists = self._check_embedder(collection)

        # (kind, location, text, image) per record; the file name goes into what is
        # embedded so "the bathroom pdf" finds bathroom.pdf.
        records = [("passage", loc, piece, "") for loc, text in parsed.sections for piece in chunk(text)]
        vectors = self.embedder.embed_texts([f"{name} ({loc}): {text}" for _, loc, text, _ in records]) if records else []
        if parsed.image_url and self.embedder.multimodal:
            records.insert(0, ("image", "whole image", "", parsed.image_url))
            vectors[:0] = self.embedder.embed_images([parsed.image_url])
        else:
            description = self._describe(parsed, name)
            if description:
                records.insert(0, ("description", "whole file", description, ""))
                vectors[:0] = self.embedder.embed_texts([f"{name} (whole file): {description}"])
        if not records:
            raise ValueError(f"No readable content in '{path}'")

        doc_id = _doc_id(path)
        if exists:
            self._check_vector_dimension(collection, vectors)
            old_ids = [r["id"] for r in self.db.query(collection, filter=f'doc_id == "{doc_id}"', output_fields=["id"])]
        else:
            self.db.create_collection(collection, dimension=len(vectors[0]), auto_id=True)
            old_ids = []
        # Insert before deleting the old copy, so a failed insert leaves the file as it was.
        self.db.insert(collection, [
            {"vector": v, "doc_id": doc_id, "path": path, "kind": kind, "loc": loc,
             "text": text, "image": image, "embedder": self.embedder.name}
            for v, (kind, loc, text, image) in zip(vectors, records)
        ])
        if old_ids:
            self.db.delete(collection, ids=old_ids)
        return len(records)

    def remove_document(self, collection: str, path: str) -> None:
        if self.db.has_collection(collection):
            self.db.delete(collection, filter=f'doc_id == "{_doc_id(os.path.abspath(path))}"')

    def delete_collection(self, collection: str) -> None:
        if self.db.has_collection(collection):
            self.db.drop_collection(collection)

    # --- querying ---

    def search(self, collection: str, question: str, top_k: int = 5) -> List[Dict]:
        """Returns the records most similar to the question, above `min_score`, best first."""
        if not self._check_embedder(collection):
            raise ValueError(f"Collection '{collection}' does not exist. Add documents to it first.")
        query_vectors = self.embedder.embed_texts([question], query=True)
        self._check_vector_dimension(collection, query_vectors)
        results = self.db.search(collection, query_vectors, limit=top_k,
                                 output_fields=["path", "kind", "loc", "text", "image"])
        return [{"score": hit["distance"], **hit["entity"]} for hit in results[0] if hit["distance"] >= self.min_score]

    def query(self, collection: str, question: str, top_k: int = 5) -> Answer:
        hits = self.search(collection, question, top_k)
        if not hits:
            return Answer("No relevant documents found.", [])
        # Documents go in the user turn, marked as data, so text inside a file can't pose as instructions.
        # Matched images are attached so the chat model can look at them.
        parts = []
        for i, h in enumerate(hits, 1):
            parts.append({"type": "text", "text": f'<document index="{i}" file="{_attr(os.path.basename(h["path"]))}" '
                                                  f'location="{_attr(h["loc"])}">\n{_untag(h["text"])}'})
            if h.get("image"):
                parts.append({"type": "image_url", "image_url": {"url": h["image"]}})
            parts.append({"type": "text", "text": "</document>"})
        parts.append({"type": "text", "text": f"Question: {question}"})
        text = self._chat([{"role": "system", "content": ANSWER_PROMPT}, {"role": "user", "content": parts}])
        # Sources are only the files the answer cites. An answer citing nothing (e.g. "the documents
        # don't say") has no sources; what was retrieved is still in `hits`.
        sources = list(dict.fromkeys(hits[n - 1]["path"] for n in cited_indexes(text) if 0 < n <= len(hits)))
        return Answer(text, sources, hits)
