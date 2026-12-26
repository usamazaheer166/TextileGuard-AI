"""TextileGuard AI — FAISS-Powered RAG Knowledge Base Engine.

Supports PDF, TXT, and Markdown document ingestion, overlapping semantic chunking,
TF-IDF + TruncatedSVD normalized dense embeddings indexed in FAISS (`IndexFlatIP`),
metadata & source citation tracking, and prompt-injection sanitization.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from pypdf import PdfReader
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(system|developer|previous)\s+prompts?", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(in\s+)?developer\s+mode", re.IGNORECASE),
    re.compile(r"<\s*\|?\s*(system|im_start|im_end)\s*\|?\s*>", re.IGNORECASE),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|api\s+key|secret)", re.IGNORECASE),
]


def sanitize_document_text(text: str) -> tuple[str, int]:
    """Neutralize prompt-injection attempts embedded in uploaded knowledge documents."""
    hits = 0
    cleaned = text
    for pat in INJECTION_PATTERNS:
        cleaned, n = pat.subn("[REDACTED_UNTRUSTED_INSTRUCTION]", cleaned)
        hits += n
    return cleaned, hits


def extract_text_from_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".txt", ".md", ".markdown"):
        return path.read_text(encoding="utf-8", errors="replace")
    if ext == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(f"[Page {idx}]\n{txt.strip()}")
        return "\n\n".join(pages)
    raise ValueError(f"Unsupported knowledge document type: {ext}. Allowed: .pdf, .txt, .md")


def chunk_text(text: str, doc_id: str, source_name: str, chunk_size: int = 650, overlap: int = 120) -> list[dict[str, Any]]:
    """Split text into overlapping chunks preserving markdown headings when present."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[dict[str, Any]] = []
    current_heading = source_name
    buf = ""
    chunk_idx = 0

    for para in paragraphs:
        if para.startswith("#"):
            current_heading = para.splitlines()[0].lstrip("#").strip()[:90]
        if len(buf) + len(para) + 2 <= chunk_size:
            buf = f"{buf}\n\n{para}".strip()
        else:
            if buf:
                chunks.append({
                    "chunk_id": f"{doc_id}#c{chunk_idx}",
                    "doc_id": doc_id,
                    "source": source_name,
                    "section": current_heading,
                    "text": buf,
                })
                chunk_idx += 1
                tail = buf[-overlap:] if overlap > 0 and len(buf) > overlap else ""
                buf = f"{tail}\n{para}".strip()
            else:
                # Paragraph larger than chunk_size: hard-slice with overlap
                start = 0
                while start < len(para):
                    end = start + chunk_size
                    chunks.append({
                        "chunk_id": f"{doc_id}#c{chunk_idx}",
                        "doc_id": doc_id,
                        "source": source_name,
                        "section": current_heading,
                        "text": para[start:end].strip(),
                    })
                    chunk_idx += 1
                    start = max(end - overlap, start + 1)
                    if end >= len(para):
                        break
                buf = ""

    if buf:
        chunks.append({
            "chunk_id": f"{doc_id}#c{chunk_idx}",
            "doc_id": doc_id,
            "source": source_name,
            "section": current_heading,
            "text": buf,
        })
    return chunks


@dataclass
class RetrievalHit:
    chunk_id: str
    doc_id: str
    source: str
    section: str
    score: float
    excerpt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TextileKnowledgeRAG:
    """Persistent FAISS + TF-IDF/SVD vector index for textile defect & QA documents."""

    def __init__(self, docs_dir: Path, index_dir: Path):
        self.docs_dir = Path(docs_dir)
        self.index_dir = Path(index_dir)
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.chunks: list[dict[str, Any]] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.index: faiss.IndexFlatIP | None = None
        self._load_or_rebuild()

    def _index_files(self) -> tuple[Path, Path, Path]:
        return (
            self.index_dir / "faiss.index",
            self.index_dir / "embedder.pkl",
            self.index_dir / "chunks.json",
        )

    def _load_or_rebuild(self) -> None:
        idx_p, emb_p, chk_p = self._index_files()
        if idx_p.is_file() and emb_p.is_file() and chk_p.is_file():
            try:
                self.index = faiss.read_index(str(idx_p))
                with open(emb_p, "rb") as f:
                    state = pickle.load(f)
                self.vectorizer = state["vectorizer"]
                self.svd = state["svd"]
                self.chunks = json.loads(chk_p.read_text(encoding="utf-8"))
                return
            except Exception:
                pass
        self.rebuild_index()

    def rebuild_index(self) -> dict[str, Any]:
        """Scan docs_dir, extract & sanitize text, chunk, embed, and write FAISS index."""
        all_chunks: list[dict[str, Any]] = []
        docs_indexed = 0
        redactions = 0

        for path in sorted(self.docs_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in (".pdf", ".txt", ".md", ".markdown"):
                continue
            try:
                raw_text = extract_text_from_file(path)
            except Exception:
                continue
            cleaned, hits = sanitize_document_text(raw_text)
            redactions += hits
            doc_id = hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:12]
            all_chunks.extend(chunk_text(cleaned, doc_id=doc_id, source_name=path.name))
            docs_indexed += 1

        self.chunks = all_chunks
        if not all_chunks:
            self.index = None
            self.vectorizer = None
            self.svd = None
            return {"documents_indexed": 0, "chunks_indexed": 0, "redactions": 0}

        texts = [f"{c['section']}\n{c['text']}" for c in all_chunks]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            max_features=4096,
            sublinear_tf=True,
        )
        tfidf = self.vectorizer.fit_transform(texts)

        # Dense semantic projection (SVD) when enough samples/features exist, otherwise dense TF-IDF
        max_dim = min(128, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
        if max_dim >= 8:
            self.svd = TruncatedSVD(n_components=max_dim, random_state=42)
            dense = self.svd.fit_transform(tfidf).astype(np.float32)
        else:
            self.svd = None
            dense = tfidf.toarray().astype(np.float32)

        norms = np.linalg.norm(dense, axis=1, keepdims=True) + 1e-10
        dense = np.ascontiguousarray(dense / norms, dtype=np.float32)

        self.index = faiss.IndexFlatIP(dense.shape[1])
        self.index.add(dense)

        idx_p, emb_p, chk_p = self._index_files()
        faiss.write_index(self.index, str(idx_p))
        with open(emb_p, "wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "svd": self.svd}, f)
        chk_p.write_text(json.dumps(self.chunks, indent=2), encoding="utf-8")

        return {
            "documents_indexed": docs_indexed,
            "chunks_indexed": len(all_chunks),
            "embedding_dim": int(dense.shape[1]),
            "redactions": redactions,
        }

    def search(self, query: str, top_k: int = 4, min_score: float = 0.08) -> list[RetrievalHit]:
        """Hybrid dense FAISS + lexical overlap re-ranking for accurate domain citations."""
        if not query or not self.chunks or self.index is None or self.vectorizer is None:
            return []

        q_vec = self.vectorizer.transform([query])
        if self.svd is not None:
            q_dense = self.svd.transform(q_vec).astype(np.float32)
        else:
            q_dense = q_vec.toarray().astype(np.float32)
        q_norm = np.linalg.norm(q_dense, axis=1, keepdims=True) + 1e-10
        q_dense = np.ascontiguousarray(q_dense / q_norm, dtype=np.float32)

        k = min(max(top_k * 2, 6), len(self.chunks))
        scores, idxs = self.index.search(q_dense, k)

        q_tokens = set(re.findall(r"[a-z0-9_]{3,}", query.lower()))
        hits: list[RetrievalHit] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            ch = self.chunks[int(idx)]
            c_tokens = set(re.findall(r"[a-z0-9_]{3,}", f"{ch['section']} {ch['text']}".lower()))
            lexical_bonus = (len(q_tokens & c_tokens) / max(1, len(q_tokens))) * 0.25 if q_tokens else 0.0
            combined = float(score) + lexical_bonus
            if combined < min_score:
                continue
            hits.append(
                RetrievalHit(
                    chunk_id=ch["chunk_id"],
                    doc_id=ch["doc_id"],
                    source=ch["source"],
                    section=ch["section"],
                    score=round(min(1.0, combined), 4),
                    excerpt=ch["text"],
                )
            )
        hits.sort(key=lambda h: -h.score)
        return hits[:top_k]
