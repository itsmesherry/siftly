"""Siftly: ask questions across your PDFs, text files, spreadsheets and images."""
import hashlib
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from dotenv import load_dotenv
from openai import OpenAI
from pymilvus import MilvusClient

from utils.parser import ParsedFile, parse
from utils.prompts import ANSWER_PROMPT, DESCRIBE_PROMPT

load_dotenv()
logger = logging.getLogger(__name__)

CHUNK_CHARS = 1500
CHUNK_OVERLAP = 200
DESCRIBE_INPUT_CHARS = 6000
EMBED_BATCH = 256


@dataclass
class Answer:
    text: str
    sources: List[str]                                   # file paths, best match first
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


def _doc_id(path: str) -> str:
    return hashlib.sha1(path.encode()).hexdigest()[:16]


class Siftly:
    """
    Indexes files into a local Milvus Lite database and answers questions about them.

    Each file is stored as its text split into passages, plus one short description
    written by the model (the description is what makes photos findable). A question
    retrieves the closest passages, drops those below `min_score`, and the model
    answers from what is left, citing them.

    Example:
        siftly = Siftly()
        siftly.add_document("my_docs", "report.pdf")
        answer = siftly.query("my_docs", "What was revenue in Q3?")
        print(answer.text, answer.sources)
    """

    def __init__(
        self,
        db_path: str = "instance/siftly.db",
        chat_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        min_score: float = 0.25,  # ponytail: cosine cutoff tuned by eye for text-embedding-3-small; raise it if unrelated files show up
    ):
        if not db_path.endswith(".db"):
            raise ValueError(f"db_path must end in .db (Milvus Lite requires it), got '{db_path}'")
        os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
        self.db = MilvusClient(db_path)
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.min_score = min_score
        self._client: Optional[OpenAI] = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(max_retries=3)  # reads OPENAI_API_KEY and raises clearly if missing
        return self._client

    # --- model calls (the only two places that talk to OpenAI) ---

    def _embed(self, texts: List[str]) -> List[List[float]]:
        vectors = []
        for i in range(0, len(texts), EMBED_BATCH):
            resp = self.client.embeddings.create(model=self.embedding_model, input=texts[i:i + EMBED_BATCH])
            vectors += [d.embedding for d in resp.data]
        return vectors

    def _chat(self, messages: List[Dict]) -> str:
        resp = self.client.chat.completions.create(model=self.chat_model, messages=messages)
        return resp.choices[0].message.content or ""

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
        Indexes a file, replacing any earlier copy of it. Returns how many passages were stored.
        Raises ValueError for unsupported files or files with no readable content.
        """
        path = os.path.abspath(path)
        name = os.path.basename(path)
        parsed = parse(path)
        for warning in parsed.warnings:
            logger.warning("%s: %s", name, warning)

        records = [("passage", loc, piece) for loc, text in parsed.sections for piece in chunk(text)]
        description = self._describe(parsed, name)
        if description:
            records.insert(0, ("description", "whole file", description))
        if not records:
            raise ValueError(f"No readable content in '{path}'")

        # The file name goes into what is embedded so "the bathroom pdf" finds bathroom.pdf.
        vectors = self._embed([f"{name} ({loc}): {text}" for _, loc, text in records])
        if not self.db.has_collection(collection):
            self.db.create_collection(collection, dimension=len(vectors[0]), auto_id=True)
        self.remove_document(collection, path)
        doc_id = _doc_id(path)
        self.db.insert(collection, [
            {"vector": v, "doc_id": doc_id, "path": path, "kind": kind, "loc": loc, "text": text}
            for v, (kind, loc, text) in zip(vectors, records)
        ])
        return len(records)

    def remove_document(self, collection: str, path: str) -> None:
        if self.db.has_collection(collection):
            self.db.delete(collection, filter=f'doc_id == "{_doc_id(os.path.abspath(path))}"')

    def delete_collection(self, collection: str) -> None:
        if self.db.has_collection(collection):
            self.db.drop_collection(collection)

    # --- querying ---

    def search(self, collection: str, question: str, top_k: int = 5) -> List[Dict]:
        """Returns the passages most similar to the question, above `min_score`, best first."""
        if not self.db.has_collection(collection):
            raise ValueError(f"Collection '{collection}' does not exist. Add documents to it first.")
        results = self.db.search(collection, self._embed([question]), limit=top_k,
                                 output_fields=["path", "kind", "loc", "text"])
        return [{"score": hit["distance"], **hit["entity"]} for hit in results[0] if hit["distance"] >= self.min_score]

    def query(self, collection: str, question: str, top_k: int = 5) -> Answer:
        hits = self.search(collection, question, top_k)
        if not hits:
            return Answer("No relevant documents found.", [])
        # Documents go in the user turn, marked as data, so text inside a file can't pose as instructions.
        docs = "\n\n".join(
            f'<document index="{i}" file="{os.path.basename(h["path"])}" location="{h["loc"]}">\n{h["text"]}\n</document>'
            for i, h in enumerate(hits, 1)
        )
        text = self._chat([
            {"role": "system", "content": ANSWER_PROMPT},
            {"role": "user", "content": f"{docs}\n\nQuestion: {question}"},
        ])
        sources = list(dict.fromkeys(h["path"] for h in hits))
        return Answer(text, sources, hits)
