"""Unit tests for shared AI Hub preprocessing helpers and script compatibility."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PREP_DIR = ROOT / "scripts" / "preprocess"
if str(PREP_DIR) not in sys.path:
    sys.path.insert(0, str(PREP_DIR))

import common  # noqa: E402


def test_normalize_text_and_sentences():
    assert common.normalize_text(None) == ""
    assert common.normalize_text("NaN") == ""
    assert common.normalize_text("  첫 줄\r\n\r\n  둘째 줄\x00  ") == "첫 줄\n둘째 줄"
    assert common.normalize_sentences([" 가 ", "", None, "나 "]) == "가\n나"
    assert common.normalize_sentences(" 단문\r\n 둘째 ") == "단문\n둘째"


def test_read_write_json_and_csv_encodings(tmp_path):
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")
    assert common.read_json(bad_json) is None

    list_json = tmp_path / "list.json"
    common.write_json(list_json, [1, 2])
    assert common.read_json(list_json, require_dict=False) == [1, 2]
    assert common.read_json(list_json, require_dict=True) is None

    jsonl = tmp_path / "out.jsonl"
    common.write_jsonl(jsonl, [{"a": "한글"}])
    assert jsonl.read_text("utf-8").strip() == '{"a": "한글"}'

    cp949_csv = tmp_path / "rows.csv"
    cp949_csv.write_bytes("문장번호,구분,내용\n2,이유,둘째 문장\n1,주문,첫째 문장\n".encode("cp949"))
    rows, enc = common.read_csv_rows_with_encoding(cp949_csv)
    assert enc == "cp949"
    assert common.reconstruct_simple_text(rows) == "첫째 문장\n둘째 문장"
    assert common.reconstruct_interpretation_text(rows) == "[주문]\n첫째 문장\n[이유]\n둘째 문장"


def test_chunk_text_modes_and_create_chunks():
    text = ("첫 번째 문장입니다. " * 25) + ("둘째 문장다. " * 25)
    admin_chunks = common.chunk_text(text, 300, 50, min_chunk_size=100)
    assert len(admin_chunks) >= 2
    assert all(len(c) >= 100 for c in admin_chunks)

    short_criminal = common.chunk_text(
        "짧은 문장입니다.",
        300,
        50,
        min_chunk_size=200,
        keep_short_single=True,
        merge_short_tail=True,
    )
    assert short_criminal == ["짧은 문장입니다."]

    docs = [
        {
            "document_id": "civil::judgment::1",
            "source_key": "J1",
            "legal_domain": "civil",
            "document_type": "judgment",
            "title": "제목",
            "authority": "법원",
            "date": "2024.01.01",
            "text": text,
        }
    ]
    records = common.create_chunks(
        docs,
        300,
        50,
        chunk_fn=lambda t, s, o: common.chunk_text(t, s, o, min_chunk_size=100),
        chunk_id_fn=lambda d, i: f"{d['document_id']}_chunk_{i:04d}",
        include_source_key=True,
    )
    assert records[0]["chunk_id"] == "civil::judgment::1_chunk_0000"
    assert records[0]["source_key"] == "J1"
    assert records[0]["total_chunks"] == len(records)


def test_deduplicate_documents_and_qa():
    docs = [
        {"document_id": "d1", "text": "short"},
        {"document_id": "d1", "text": "longer text"},
        {"document_id": "d2", "text": "other"},
    ]
    deduped = common.deduplicate_documents(docs, key_fn=lambda d: (d["document_id"],))
    assert [d["text"] for d in deduped] == ["longer text", "other"]

    qa = [
        {"document_id": "d1", "question": "q1", "answer": "a1"},
        {"document_id": "d1", "question": "q1", "answer": "a1"},
        {"document_id": "d2", "question": "q2", "answer": "a2"},
    ]
    unique_qa, dups = common.deduplicate_qa_records(
        qa, key_fn=lambda r: (r["document_id"], r["question"], r["answer"])
    )
    assert dups == 1
    assert len(unique_qa) == 2


def test_all_four_preprocessors_import_and_chunk():
    for mod_name in ("preprocess_admin", "preprocess_civil", "preprocess_criminal", "preprocess_intel"):
        mod = importlib.import_module(mod_name)
        assert callable(mod.main)
        assert callable(mod.preprocess)
        chunks = mod.chunk_text("법률 문장입니다. " * 30, 260, 40)
        assert chunks
