"""Offline smoke test: fake embeddings and chat, real parsing and real Milvus Lite.
Run: python test_siftly.py   (or pytest)"""
import hashlib
import math
import os
import re
import tempfile

from PIL import Image

from siftly import Siftly, chunk


class OfflineSiftly(Siftly):
    """Swaps OpenAI for a bag-of-words embedding and a canned chat reply."""

    def _embed(self, texts):
        vectors = []
        for t in texts:
            v = [0.0] * 1024
            for word in re.findall(r"[a-z]+", t.lower()):
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 1024] += 1
            n = math.sqrt(sum(x * x for x in v)) or 1
            vectors.append([x / n for x in v])
        return vectors

    def _chat(self, messages):
        self.last_messages = messages
        return "a picture of a sunset" if "Describe" in messages[0]["content"] else "answer [1]"


def test_all():
    with tempfile.TemporaryDirectory() as d:
        s = OfflineSiftly(os.path.join(d, "t.db"))
        txt = os.path.join(d, "notes.txt")
        with open(txt, "w") as f:
            f.write("The warehouse lease renews in March. " * 200)  # long enough to need several passages
        csv = os.path.join(d, "sales.csv")
        with open(csv, "w") as f:
            f.write("region,revenue\n" + "\n".join(f"north,{i}" for i in range(120)))
        gif = os.path.join(d, "sunset.gif")
        Image.new("P", (40, 40)).save(gif)  # palette image: used to crash the JPEG conversion

        n = s.add_document("c", txt)
        assert n > 2, n
        assert s.add_document("c", txt) == n                          # re-adding replaces, no duplicates
        assert len(s.db.query("c", filter='kind != ""', output_fields=["path"])) == n
        assert s.add_document("c", csv) == 4                          # description + 3 sections of 50 rows
        assert s.add_document("c", gif) == 1                          # description only (no OCR text)

        a = s.query("c", "when does the warehouse lease renew")
        assert a.sources[0] == txt and a.text == "answer [1]", a
        assert "<document" in s.last_messages[1]["content"]
        assert "warehouse" not in s.last_messages[0]["content"]       # file text stays out of the system prompt
        assert s.query("c", "sunset picture").sources[0] == gif
        assert s.query("c", "zebra quantum").sources == []            # nothing relevant -> no LLM call, no sources

        s.remove_document("c", txt)
        assert txt not in s.query("c", "warehouse lease").sources

        docx = os.path.join(d, "x.docx")
        open(docx, "w").close()
        for fails in (lambda: s.add_document("c", docx), lambda: Siftly(os.path.join(d, "VECTORSTORE"))):
            try:
                fails()
                raise AssertionError("should have raised")
            except ValueError:
                pass

    assert chunk("") == [] and chunk("short") == ["short"]
    pieces = chunk("word " * 1000)
    assert all(len(p) <= 1500 for p in pieces) and len(pieces) > 3


if __name__ == "__main__":
    test_all()
    print("ok")
