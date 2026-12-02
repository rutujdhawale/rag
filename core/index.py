"""
core/index.py

Persistent, incremental hybrid index.

Source of truth is SQLite (documents, chunks, embedding cache). FAISS and
BM25 are derived structures:

* FAISS `IndexFlatIP` over L2-normalized vectors (= cosine similarity),
  persisted atomically with a manifest. If the manifest does not match the
  chunk set in SQLite (e.g. indexing was interrupted), FAISS is rebuilt from
  cached vectors, so nothing is re-embedded.
* BM25 (rank-bm25 Okapi) over a proper lowercase tokenizer, rebuilt in memory.

Documents are fingerprinted with SHA-256. Unchanged files are skipped,
changed files are re-chunked (only new chunk texts are embedded), deleted
files have their chunks and vectors removed, duplicate files (same hash as
another indexed file) are reported and skipped.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from core.textutil import count_tokens, sha256_file, sha256_text, tokenize
from storage.db import Database, now

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx", ".csv", ".xlsx"}

EmbedFn = Callable[[List[str]], np.ndarray]
ProgressFn = Callable[[dict], None]


class IndexingCancelled(Exception):
    pass


@dataclass
class Chunk:
    id: str
    document_id: str
    source: str
    page: Optional[int]
    ordinal: int
    text: str
    token_count: int
    file_type: str = ""

    @property
    def label(self) -> str:
        return f"{self.source}" + (f" p.{self.page}" if self.page else "")


@dataclass
class IndexReport:
    added: List[str] = field(default_factory=list)
    updated: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    unchanged: List[str] = field(default_factory=list)
    duplicates: List[tuple] = field(default_factory=list)  # (file, duplicate_of)
    failed: List[tuple] = field(default_factory=list)  # (file, error)
    chunks_embedded: int = 0
    chunks_from_cache: int = 0
    seconds: float = 0.0

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)

    def summary(self) -> str:
        return (
            f"{len(self.added)} added, {len(self.updated)} updated, {len(self.removed)} removed, "
            f"{len(self.unchanged)} unchanged, {len(self.duplicates)} duplicate, "
            f"{len(self.failed)} failed; {self.chunks_embedded} chunks embedded, "
            f"{self.chunks_from_cache} from cache in {self.seconds:.1f}s"
        )


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
class Embedder:
    """Lazy SentenceTransformer wrapper with a SQLite-backed embedding cache."""

    def __init__(self, db: Database, model_name: str, device: str = "auto",
                 batch_size: int = 32, encode_fn: Optional[EmbedFn] = None):
        self.db = db
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._encode_fn = encode_fn
        self._model = None
        self._lock = threading.Lock()
        self.dim: Optional[int] = None

    def _load(self):
        if self._encode_fn is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from sentence_transformers import SentenceTransformer

            device = self.device
            if device == "auto":
                try:
                    import torch

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    device = "cpu"
            t = time.perf_counter()
            self._model = SentenceTransformer(self.model_name, device=device)
            logger.info("embedding model loaded", extra={"data": {
                "model": self.model_name, "device": device,
                "seconds": round(time.perf_counter() - t, 2)}})

    @property
    def loaded(self) -> bool:
        return self._model is not None or self._encode_fn is not None

    def _encode(self, texts: List[str]) -> np.ndarray:
        self._load()
        if self._encode_fn is not None:
            vecs = np.asarray(self._encode_fn(texts), dtype="float32")
        else:
            vecs = self._model.encode(texts, batch_size=self.batch_size,
                                      normalize_embeddings=True, show_progress_bar=False,
                                      convert_to_numpy=True).astype("float32")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]

    def embed_texts(self, texts: Sequence[str], hashes: Optional[Sequence[str]] = None
                    ) -> tuple[np.ndarray, int]:
        """Embed texts using the cache. Returns (matrix, number_newly_embedded)."""
        hashes = list(hashes) if hashes is not None else [sha256_text(t) for t in texts]
        cached = self.get_cached(hashes)
        missing = [i for i, h in enumerate(hashes) if h not in cached]
        if missing:
            new_vecs = self._encode([texts[i] for i in missing])
            self.dim = new_vecs.shape[1]
            with self.db.transaction() as conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO embeddings(text_hash, model, dim, vector) VALUES(?,?,?,?)",
                    [(hashes[i], self.model_name, int(new_vecs.shape[1]), new_vecs[j].tobytes())
                     for j, i in enumerate(missing)],
                )
            for j, i in enumerate(missing):
                cached[hashes[i]] = new_vecs[j]
        if not hashes:
            return np.zeros((0, self.dim or 0), dtype="float32"), 0
        mat = np.vstack([cached[h] for h in hashes]).astype("float32")
        self.dim = mat.shape[1]
        return mat, len(missing)

    def get_cached(self, hashes: Sequence[str]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        uniq = list(dict.fromkeys(hashes))
        for start in range(0, len(uniq), 500):
            part = uniq[start:start + 500]
            rows = self.db.query(
                f"SELECT text_hash, vector FROM embeddings WHERE model=? AND text_hash IN "
                f"({','.join('?' * len(part))})",
                [self.model_name, *part],
            )
            for r in rows:
                out[r["text_hash"]] = np.frombuffer(r["vector"], dtype="float32")
        return out


# ---------------------------------------------------------------------------
# Loading and chunking
# ---------------------------------------------------------------------------
# Bump when clean_text or chunking changes so existing indexes re-chunk on next sync.
TEXT_PIPELINE_VERSION = 2
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")


def clean_text(text: str) -> str:
    """Normalise extracted text: NFKC folds PDF ligatures (U+FB01 -> "fi") and
    full-width forms, soft hyphens are dropped and words split across lines
    ("interdisci-" + newline + "plinary") are re-joined. Improves BM25 and the reranker."""
    text = unicodedata.normalize("NFKC", text or "").replace("\u00ad", "")
    return _HYPHEN_BREAK.sub(r"\1\2", text)


def load_file_pages(path: Path) -> List[tuple]:
    """Return [(page_number_or_None, text)]. Raises on failure (caller reports it).

    Uses light-weight readers directly (PyMuPDF, python-docx, csv, openpyxl).
    Spreadsheet rows become "header: value" lines so each row stays readable
    on its own after chunking.
    """
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            import fitz  # PyMuPDF: fast, good reading order
        except ImportError:
            from pypdf import PdfReader

            return [(i + 1, pg.extract_text() or "") for i, pg in enumerate(PdfReader(str(path)).pages)]
        with fitz.open(str(path)) as pdf:
            return [(i + 1, page.get_text("text")) for i, page in enumerate(pdf)]
    if ext in (".md", ".markdown", ".txt"):
        return [(None, path.read_text(encoding="utf-8", errors="replace"))]
    if ext == ".docx":
        from docx import Document as DocxDocument

        doc = DocxDocument(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return [(None, "\n".join(parts))]
    if ext == ".csv":
        import csv

        with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
            return [(None, _rows_to_text(list(csv.reader(fh))))]
    if ext == ".xlsx":
        from openpyxl import load_workbook

        wb = load_workbook(str(path), read_only=True, data_only=True)
        try:
            return [(i + 1, f"Sheet: {ws.title}\n" + _rows_to_text(
                        [["" if v is None else str(v) for v in row] for row in ws.iter_rows(values_only=True)]))
                    for i, ws in enumerate(wb.worksheets)]
        finally:
            wb.close()
    raise ValueError(f"Unsupported file type: {ext}")


def _rows_to_text(rows: List[List[str]]) -> str:
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    header = [h.strip() or f"column {i + 1}" for i, h in enumerate(rows[0])]
    lines = []
    for r in rows[1:]:
        cells = [f"{header[i] if i < len(header) else f'column {i + 1}'}: {c.strip()}"
                 for i, c in enumerate(r) if c.strip()]
        lines.append("; ".join(cells))
    return "\n".join(lines) if lines else " | ".join(header)


def chunk_pages(pages: List[tuple], chunk_size: int, chunk_overlap: int) -> List[tuple]:
    """Split page texts into chunks. Returns [(page, text)] in document order."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    out = []
    for page, text in pages:
        text = (text or "").replace("\x00", "").strip()
        if not text:
            continue
        for piece in splitter.split_text(text):
            piece = piece.strip()
            if len(piece) >= 20:
                out.append((page, piece))
    return out


# ---------------------------------------------------------------------------
# Hybrid index
# ---------------------------------------------------------------------------
class HybridIndex:
    def __init__(self, db: Database, embedder: Embedder, index_dir: Path | str,
                 chunk_size: int = 1000, chunk_overlap: int = 150):
        self.db = db
        self.embedder = embedder
        self.index_dir = Path(index_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._lock = threading.RLock()
        self.chunks: List[Chunk] = []
        self._by_id: Dict[str, int] = {}
        self._faiss = None
        self._bm25 = None
        self.ready = False

    # -- status ----------------------------------------------------------------
    @property
    def size(self) -> int:
        return len(self.chunks)

    def documents(self) -> List[dict]:
        return [dict(r) for r in self.db.query("SELECT * FROM documents ORDER BY filename")]

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        i = self._by_id.get(chunk_id)
        return self.chunks[i] if i is not None else None

    # -- synchronisation with the data folder ------------------------------------
    def pending_changes(self, data_dir: Path | str) -> List[str]:
        """Files that a sync would (re)index or remove, from size and mtime only (no hashing,
        no models). Empty means the index is up to date."""
        data_dir = Path(data_dir)
        files = [p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS] \
            if data_dir.exists() else []
        signature = f"text-v{TEXT_PIPELINE_VERSION}|{self.chunk_size}|{self.chunk_overlap}"
        if files and self.db.get_state("index_text_signature") != signature:
            return [p.name for p in files]
        known = {r["path"]: dict(r) for r in self.db.query("SELECT path, filename, size_bytes, mtime, status "
                                                            "FROM documents")}
        out, current = [], set()
        for path in files:
            rpath = str(path.resolve())
            current.add(rpath)
            row, st = known.get(rpath), path.stat()
            if row is None or row["size_bytes"] != st.st_size or abs(row["mtime"] - st.st_mtime) >= 1e-6:
                out.append(path.name)
        out += [r["filename"] for path, r in known.items() if path not in current]
        return out

    def sync(self, data_dir: Path | str, progress: Optional[ProgressFn] = None,
             cancel: Optional[threading.Event] = None) -> IndexReport:
        """Bring the index in line with the files in `data_dir` (incremental)."""
        t0 = time.perf_counter()
        report = IndexReport()
        data_dir = Path(data_dir)
        exts = SUPPORTED_EXTENSIONS
        files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts) \
            if data_dir.exists() else []
        emit = progress or (lambda e: None)
        # Re-chunk everything when the text pipeline or chunk settings changed.
        signature = f"text-v{TEXT_PIPELINE_VERSION}|{self.chunk_size}|{self.chunk_overlap}"
        reprocess = self.db.get_state("index_text_signature") != signature

        known = {r["path"]: dict(r) for r in self.db.query("SELECT * FROM documents")}
        current_paths = {str(p.resolve()) for p in files}

        # 1. removed files
        for path, row in known.items():
            if path not in current_paths:
                self._delete_document_rows(row["id"])
                report.removed.append(row["filename"])
        # 2. new / changed files
        seen_hashes: Dict[str, str] = {
            r["sha256"]: r["filename"] for r in known.values()
            if r["path"] in current_paths and r["status"] == "indexed"
        }
        for n, path in enumerate(files, 1):
            if cancel is not None and cancel.is_set():
                raise IndexingCancelled()
            rpath = str(path.resolve())
            stat = path.stat()
            row = known.get(rpath)
            if row and not reprocess and row["status"] == "indexed" and row["size_bytes"] == stat.st_size \
                    and abs(row["mtime"] - stat.st_mtime) < 1e-6:
                report.unchanged.append(path.name)
                continue
            emit({"stage": "fingerprint", "file": path.name, "n": n, "total": len(files)})
            digest = sha256_file(path)
            if row and not reprocess and row["sha256"] == digest and row["status"] == "indexed":
                self.db.execute("UPDATE documents SET mtime=?, size_bytes=? WHERE id=?",
                                (stat.st_mtime, stat.st_size, row["id"]))
                report.unchanged.append(path.name)
                continue
            dup_of = seen_hashes.get(digest)
            if dup_of and dup_of != path.name:
                report.duplicates.append((path.name, dup_of))
                self._upsert_document(rpath, path, digest, stat, status="duplicate",
                                      error=f"same content as {dup_of}")
                continue
            emit({"stage": "load", "file": path.name, "n": n, "total": len(files)})
            try:
                stats = self._index_file(path, rpath, digest, stat, emit, cancel)
            except IndexingCancelled:
                raise
            except Exception as exc:  # report and continue with other files
                logger.exception("indexing failed for %s", path.name)
                report.failed.append((path.name, f"{type(exc).__name__}: {exc}"))
                self._upsert_document(rpath, path, digest, stat, status="failed", error=str(exc))
                continue
            report.chunks_embedded += stats["embedded"]
            report.chunks_from_cache += stats["cached"]
            (report.updated if row else report.added).append(path.name)
            seen_hashes[digest] = path.name

        self.db.set_state("index_text_signature", signature)
        self.load(force_rebuild=report.changed)
        report.seconds = time.perf_counter() - t0
        logger.info("index sync", extra={"data": {"summary": report.summary()}})
        return report

    def _upsert_document(self, rpath: str, path: Path, digest: str, stat, status: str,
                         error: Optional[str] = None, pages: int = 0, chunk_count: int = 0) -> str:
        doc_id = sha256_text(rpath)[:16]
        self.db.execute(
            """INSERT INTO documents(id, path, filename, file_type, size_bytes, mtime, sha256, pages,
                                     chunk_count, status, error, indexed_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(path) DO UPDATE SET size_bytes=excluded.size_bytes, mtime=excluded.mtime,
                 sha256=excluded.sha256, pages=excluded.pages, chunk_count=excluded.chunk_count,
                 status=excluded.status, error=excluded.error, indexed_at=excluded.indexed_at""",
            (doc_id, rpath, path.name, path.suffix.lower().lstrip("."), stat.st_size, stat.st_mtime,
             digest, pages, chunk_count, status, error, now()),
        )
        return doc_id

    def _index_file(self, path: Path, rpath: str, digest: str, stat, emit: ProgressFn,
                    cancel: Optional[threading.Event]) -> dict:
        pages = [(pg, clean_text(t)) for pg, t in load_file_pages(path)]
        pieces = chunk_pages(pages, self.chunk_size, self.chunk_overlap)
        if not pieces:
            raise ValueError("no extractable text")
        doc_id = sha256_text(rpath)[:16]
        hashes = [sha256_text(t) for _, t in pieces]
        emit({"stage": "embed", "file": path.name, "chunks": len(pieces)})
        if cancel is not None and cancel.is_set():
            raise IndexingCancelled()
        _, newly = self.embedder.embed_texts([t for _, t in pieces], hashes)
        # Atomic swap of the document's chunks.
        with self.db.transaction() as conn:
            self._upsert_document(rpath, path, digest, stat, status="indexed",
                                  pages=len(pages), chunk_count=len(pieces))
            conn.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
            conn.executemany(
                "INSERT INTO chunks(id, document_id, ordinal, page, text, text_hash, token_count, meta)"
                " VALUES(?,?,?,?,?,?,?,?)",
                [(f"{doc_id}:{i:05d}", doc_id, i, page, text, hashes[i], count_tokens(text),
                  json.dumps({"file_type": path.suffix.lower().lstrip(".")}))
                 for i, (page, text) in enumerate(pieces)],
            )
        return {"embedded": newly, "cached": len(pieces) - newly}

    def _delete_document_rows(self, doc_id: str) -> None:
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id=?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))

    def delete_document(self, name_or_id: str, delete_file: bool = False) -> Optional[str]:
        """Remove a document's chunks and vectors from the index. Returns the filename."""
        row = self.db.query_one("SELECT * FROM documents WHERE id=? OR filename=?",
                                (name_or_id, name_or_id))
        if row is None:
            return None
        self._delete_document_rows(row["id"])
        if delete_file:
            try:
                os.remove(row["path"])
            except OSError:
                logger.warning("could not delete file %s", row["path"])
        self.prune_embedding_cache()
        self.load(force_rebuild=True)
        return row["filename"]

    def prune_embedding_cache(self) -> int:
        cur = self.db.execute(
            "DELETE FROM embeddings WHERE model=? AND text_hash NOT IN (SELECT text_hash FROM chunks)",
            (self.embedder.model_name,))
        return cur.rowcount or 0

    # -- load / persist derived structures ---------------------------------------
    def _chunk_set_fingerprint(self, ids: Iterable[str]) -> str:
        return sha256_text("\n".join(ids) + "|" + self.embedder.model_name)

    def load(self, force_rebuild: bool = False) -> None:
        """Load chunks from SQLite and (re)build FAISS + BM25."""
        import faiss
        from rank_bm25 import BM25Okapi

        with self._lock:
            rows = self.db.query(
                "SELECT c.id, c.document_id, c.ordinal, c.page, c.text, c.text_hash, c.token_count,"
                " d.filename, d.file_type FROM chunks c JOIN documents d ON d.id=c.document_id"
                " WHERE d.status='indexed' ORDER BY d.filename, c.ordinal")
            chunks = [Chunk(r["id"], r["document_id"], r["filename"], r["page"], r["ordinal"],
                            r["text"], r["token_count"], r["file_type"]) for r in rows]
            fp = self._chunk_set_fingerprint(c.id for c in chunks)
            index_path = self.index_dir / "index.faiss"
            manifest_path = self.index_dir / "manifest.json"
            index = None
            if not force_rebuild and index_path.exists() and manifest_path.exists():
                try:
                    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if manifest.get("fingerprint") == fp:
                        index = faiss.read_index(str(index_path))
                        if index.ntotal != len(chunks):
                            index = None
                except Exception:
                    logger.warning("FAISS index unreadable, rebuilding from cache")
                    index = None
            if index is None and chunks:
                mat, _ = self.embedder.embed_texts([c.text for c in chunks],
                                                   [r["text_hash"] for r in rows])
                index = faiss.IndexFlatIP(mat.shape[1])
                index.add(mat)
                self._persist(index, fp, len(chunks))
            self.chunks = chunks
            self._by_id = {c.id: i for i, c in enumerate(chunks)}
            self._faiss = index
            self._bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks]) if chunks else None
            self.ready = True

    def _persist(self, index, fingerprint: str, n: int) -> None:
        """Atomic write: temp files then os.replace, manifest written last."""
        import faiss

        self.index_dir.mkdir(parents=True, exist_ok=True)
        tmp_index = self.index_dir / "index.faiss.tmp"
        tmp_manifest = self.index_dir / "manifest.json.tmp"
        faiss.write_index(index, str(tmp_index))
        tmp_manifest.write_text(json.dumps({
            "fingerprint": fingerprint, "chunks": n, "model": self.embedder.model_name,
            "written_at": now()}), encoding="utf-8")
        os.replace(tmp_index, self.index_dir / "index.faiss")
        os.replace(tmp_manifest, self.index_dir / "manifest.json")

    # -- search ---------------------------------------------------------------------
    def dense_search(self, query: str, k: int, query_vec: Optional[np.ndarray] = None,
                     allowed: Optional[set] = None) -> List[tuple]:
        """Return [(chunk_index, cosine)] best first."""
        if not self.chunks or self._faiss is None:
            return []
        vec = query_vec if query_vec is not None else self.embedder.embed_query(query)
        n = len(self.chunks) if allowed is not None else min(k, len(self.chunks))
        scores, ids = self._faiss.search(vec.reshape(1, -1).astype("float32"), n)
        out = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0 or (allowed is not None and i not in allowed):
                continue
            out.append((int(i), float(s)))
            if len(out) >= k:
                break
        return out

    def sparse_search(self, query: str, k: int, allowed: Optional[set] = None) -> List[tuple]:
        """Return [(chunk_index, bm25_score)] best first (only positive scores)."""
        if not self.chunks or self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        order = np.argsort(-scores)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if allowed is not None and int(i) not in allowed:
                continue
            out.append((int(i), float(scores[i])))
            if len(out) >= k:
                break
        return out

    def allowed_indices(self, sources: Optional[Sequence[str]] = None,
                        file_types: Optional[Sequence[str]] = None,
                        pages: Optional[tuple] = None) -> Optional[set]:
        """Metadata filter -> set of chunk indices (None means no filter)."""
        if not sources and not file_types and not pages:
            return None
        srcs = {s.lower() for s in sources or []}
        types = {t.lower().lstrip(".") for t in file_types or []}
        out = set()
        for i, c in enumerate(self.chunks):
            if srcs and not any(s in c.source.lower() for s in srcs):
                continue
            if types and c.file_type.lower() not in types:
                continue
            if pages and (c.page is None or not pages[0] <= c.page <= pages[1]):
                continue
            out.add(i)
        return out

    # -- integrity --------------------------------------------------------------------
    def integrity_check(self) -> dict:
        problems = []
        db_status = self.db.integrity_check()
        if db_status != "ok":
            problems.append(f"sqlite: {db_status}")
        n_rows = self.db.query_one(
            "SELECT COUNT(*) FROM chunks c JOIN documents d ON d.id=c.document_id"
            " WHERE d.status='indexed'")[0]
        if self._faiss is not None and self._faiss.ntotal != n_rows:
            problems.append(f"faiss has {self._faiss.ntotal} vectors, sqlite has {n_rows} chunks")
        missing = self.db.query_one(
            "SELECT COUNT(*) FROM chunks WHERE text_hash NOT IN"
            " (SELECT text_hash FROM embeddings WHERE model=?)", (self.embedder.model_name,))[0]
        if missing:
            problems.append(f"{missing} chunks have no cached embedding")
        orphans = self.db.query_one(
            "SELECT COUNT(*) FROM chunks WHERE document_id NOT IN (SELECT id FROM documents)")[0]
        if orphans:
            problems.append(f"{orphans} orphan chunks")
        for row in self.db.query("SELECT filename, path FROM documents WHERE status='indexed'"):
            if not Path(row["path"]).exists():
                problems.append(f"file missing on disk: {row['filename']}")
        return {"ok": not problems, "problems": problems, "chunks": n_rows,
                "vectors": self._faiss.ntotal if self._faiss is not None else 0}
