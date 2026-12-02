"""Incremental indexing, deletion, duplicates, failures, integrity, persistence."""

import threading
from pathlib import Path

import pytest

from core.index import Embedder, HybridIndex, IndexingCancelled, chunk_pages, load_file_pages
from storage.db import Database
from tests.fakes import CountingEmbed

TCP = ("TCP (Transmission Control Protocol) is a connection-oriented protocol. It retransmits lost "
       "packets and provides flow control and reliable ordered delivery between hosts. ") * 3
UDP = ("UDP (User Datagram Protocol) is connectionless and faster. It does not retransmit lost packets "
       "and is used for streaming, DNS and gaming traffic. ") * 3
ML = ("Machine learning is a subset of artificial intelligence where systems learn patterns from data "
      "instead of being explicitly programmed. Deep learning uses neural networks. ") * 3


@pytest.fixture
def env(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "tcp.txt").write_text(TCP, encoding="utf-8")
    (data / "udp.md").write_text("# UDP\n\n" + UDP, encoding="utf-8")
    from docx import Document

    d = Document()
    d.add_paragraph(ML)
    d.save(str(data / "ml.docx"))
    db = Database(tmp_path / "t.db")
    counter = CountingEmbed()
    emb = Embedder(db, "fake-model", encode_fn=counter)
    idx = HybridIndex(db, emb, tmp_path / "idx", chunk_size=300, chunk_overlap=30)
    return data, db, idx, counter, tmp_path


def test_initial_sync_indexes_all_supported_types(env):
    data, db, idx, counter, _ = env
    rep = idx.sync(data)
    assert sorted(rep.added) == ["ml.docx", "tcp.txt", "udp.md"]
    assert idx.size > 3
    assert {c.source for c in idx.chunks} == {"ml.docx", "tcp.txt", "udp.md"}
    assert idx.integrity_check()["ok"]


def test_unchanged_files_are_skipped_without_embedding(env):
    data, db, idx, counter, _ = env
    idx.sync(data)
    before = counter.texts
    rep = idx.sync(data)
    assert not rep.changed
    assert len(rep.unchanged) == 3
    assert counter.texts == before


def test_changed_file_only_embeds_new_chunks(env):
    data, db, idx, counter, _ = env
    idx.sync(data)
    before = counter.texts
    (data / "tcp.txt").write_text(TCP + " Extra sentence about congestion control windows.", encoding="utf-8")
    rep = idx.sync(data)
    assert rep.updated == ["tcp.txt"]
    new_embedded = counter.texts - before
    assert 0 < new_embedded < idx.size  # cache reused for identical chunks
    assert any("congestion" in c.text for c in idx.chunks)


def test_deleted_file_removes_chunks_and_vectors(env):
    data, db, idx, counter, _ = env
    idx.sync(data)
    (data / "udp.md").unlink()
    rep = idx.sync(data)
    assert rep.removed == ["udp.md"]
    assert all(c.source != "udp.md" for c in idx.chunks)
    chk = idx.integrity_check()
    assert chk["ok"] and chk["vectors"] == idx.size


def test_delete_document_api(env):
    data, db, idx, counter, _ = env
    idx.sync(data)
    assert idx.delete_document("tcp.txt") == "tcp.txt"
    assert all(c.source != "tcp.txt" for c in idx.chunks)
    assert idx.integrity_check()["ok"]
    assert idx.delete_document("nope.pdf") is None


def test_duplicate_content_detected(env):
    data, db, idx, counter, _ = env
    (data / "tcp_copy.txt").write_text(TCP, encoding="utf-8")
    rep = idx.sync(data)
    assert len(rep.duplicates) == 1
    assert {c.source for c in idx.chunks} == {"ml.docx", "tcp.txt", "udp.md"} or \
           {c.source for c in idx.chunks} == {"ml.docx", "tcp_copy.txt", "udp.md"}


def test_failed_document_is_reported_not_fatal(env):
    data, db, idx, counter, _ = env
    (data / "broken.pdf").write_bytes(b"this is not a pdf")
    (data / "empty.txt").write_text("   ", encoding="utf-8")
    rep = idx.sync(data)
    failed = dict(rep.failed)
    assert "broken.pdf" in failed and "empty.txt" in failed
    assert len(rep.added) == 3
    statuses = {d["filename"]: d["status"] for d in idx.documents()}
    assert statuses["broken.pdf"] == "failed"


def test_persisted_index_reloads_without_reembedding(env):
    data, db, idx, counter, tmp = env
    idx.sync(data)
    counter2 = CountingEmbed()
    idx2 = HybridIndex(db, Embedder(db, "fake-model", encode_fn=counter2), tmp / "idx")
    idx2.load()
    assert idx2.size == idx.size
    assert counter2.texts == 0  # FAISS file + manifest matched


def test_corrupt_faiss_file_is_rebuilt_from_cache(env):
    data, db, idx, counter, tmp = env
    idx.sync(data)
    (tmp / "idx" / "index.faiss").write_bytes(b"garbage")
    counter2 = CountingEmbed()
    idx2 = HybridIndex(db, Embedder(db, "fake-model", encode_fn=counter2), tmp / "idx")
    idx2.load()
    assert idx2.size == idx.size and counter2.texts == 0  # vectors came from the SQLite cache
    assert idx2.integrity_check()["ok"]


def test_cancelled_indexing_leaves_consistent_state(env):
    data, db, idx, counter, _ = env
    cancel = threading.Event()
    seen = []

    def progress(e):
        seen.append(e)
        if e["stage"] == "load" and len([x for x in seen if x["stage"] == "load"]) == 2:
            cancel.set()

    with pytest.raises(IndexingCancelled):
        idx.sync(data, progress=progress, cancel=cancel)
    idx.load()
    assert idx.integrity_check()["ok"]
    rep = idx.sync(data)  # resumes: remaining files get indexed
    assert idx.integrity_check()["ok"]
    assert {c.source for c in idx.chunks} == {"ml.docx", "tcp.txt", "udp.md"}


def test_metadata_filter_and_search(env):
    data, db, idx, counter, _ = env
    idx.sync(data)
    allowed = idx.allowed_indices(sources=["udp"])
    assert allowed and all(idx.chunks[i].source == "udp.md" for i in allowed)
    hits = idx.sparse_search("retransmits lost packets", 5, allowed=allowed)
    assert all(idx.chunks[i].source == "udp.md" for i, _ in hits)
    dense = idx.dense_search("machine learning neural networks", 3)
    assert idx.chunks[dense[0][0]].source == "ml.docx"


def test_chunk_ids_are_unique_and_stable(env):
    data, db, idx, counter, _ = env
    idx.sync(data)
    ids = [c.id for c in idx.chunks]
    assert len(ids) == len(set(ids))
    idx.load(force_rebuild=True)
    assert [c.id for c in idx.chunks] == ids


def test_chunk_pages_keeps_page_numbers():
    pieces = chunk_pages([(1, "alpha " * 100), (2, "beta " * 100)], 200, 20)
    assert {p for p, _ in pieces} == {1, 2}


def test_text_pipeline_change_rechunks_existing_index_using_cache(env):
    data, db, idx, counter, _ = env
    idx.sync(data)
    before = counter.texts
    db.set_state("index_text_signature", "text-v1|300|30")  # simulate an index built by older code
    rep = idx.sync(data)
    assert sorted(rep.updated) == ["ml.docx", "tcp.txt", "udp.md"] and not rep.unchanged
    assert counter.texts == before  # identical chunk texts come from the embedding cache
    assert not idx.sync(data).changed


def test_clean_text_folds_ligatures_and_joins_broken_words():
    from core.index import clean_text

    assert clean_text("artiﬁcial interdisci-\nplinary well-known so­ft") == \
        "artificial interdisciplinary well-known soft"


def test_csv_and_xlsx_rows_become_readable_lines(tmp_path):
    (tmp_path / "ports.csv").write_text("protocol,port\nHTTP,80\nHTTPS,443\n,\n", encoding="utf-8")
    [(page, text)] = load_file_pages(tmp_path / "ports.csv")
    assert page is None and text.splitlines() == ["protocol: HTTP; port: 80", "protocol: HTTPS; port: 443"]

    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Ports"
    ws.append(["protocol", "port"])
    ws.append(["DNS", 53])
    wb.save(str(tmp_path / "ports.xlsx"))
    [(page, text)] = load_file_pages(tmp_path / "ports.xlsx")
    assert page == 1 and text == "Sheet: Ports\nprotocol: DNS; port: 53"
