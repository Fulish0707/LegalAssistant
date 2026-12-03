"""Shared normalization, IO, reconstruction, deduplication, and chunking helpers for AI Hub preprocessors."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Callable, Sequence

DEFAULT_BOUNDARIES: tuple[str, ...] = ("\n", "다.", "함.", ". ")
CRIMINAL_BOUNDARIES: tuple[str, ...] = ("\n", "다.", "함.", "니다.", ". ")
_DEFAULT_LOGGER = logging.getLogger(__name__)


def normalize_text(value: Any) -> str:
    """Normalize text or scalar values, removing NULs, `'nan'`, and blank lines."""
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)

    value = value.strip()
    if not value or value.lower() == "nan":
        return ""

    value = value.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.strip() for line in value.splitlines() if line.strip())


def normalize_sentences(sentences: Any) -> str:
    """Normalize AI Hub `sentences` whether formatted as a string or list of lines."""
    if isinstance(sentences, str):
        return normalize_text(sentences)
    if isinstance(sentences, list):
        parts = [cleaned for item in sentences if isinstance(item, str) and (cleaned := normalize_text(item))]
        return "\n".join(parts)
    return ""


def read_json(
    path: Path,
    *,
    require_dict: bool = False,
    log: logging.Logger | None = None,
) -> dict[str, Any] | None:
    """Load UTF-8 (with optional BOM) JSON, returning None on error or non-dict when required."""
    active_log = log or _DEFAULT_LOGGER
    try:
        with path.open("r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if require_dict and not isinstance(data, dict):
            return None
        return data
    except Exception as exc:
        active_log.warning("JSON 읽기 실패: %s | %s", path, exc)
        return None


def write_json(path: Path, data: Any) -> None:
    """Write pretty-printed UTF-8 JSON, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """Write UTF-8 JSONL lines, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_csv_rows_with_encoding(
    path: Path,
    *,
    encodings: Sequence[str] = ("utf-8-sig", "utf-8", "cp949", "euc-kr"),
    check_fieldnames: bool = True,
    log: logging.Logger | None = None,
) -> tuple[list[dict[str, str]], str | None]:
    """Read CSV DictReader rows while falling back across common Korean encodings."""
    active_log = log or _DEFAULT_LOGGER
    for encoding in encodings:
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                reader = csv.DictReader(f)
                if check_fieldnames and not reader.fieldnames:
                    return [], encoding
                return [dict(row) for row in reader], encoding
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            active_log.warning("CSV 읽기 실패: %s | %s", path, exc)
            return [], None

    active_log.warning("CSV 인코딩 확인 실패: %s", path)
    return [], None


def safe_sentence_number(row: dict[str, Any]) -> tuple[int, str]:
    """Return a stable numeric sort key for CSV sentence rows."""
    raw = normalize_text(row.get("문장번호"))
    try:
        return int(float(raw)), raw
    except (TypeError, ValueError):
        return 10**12, raw


def reconstruct_simple_text(rows: Sequence[dict[str, Any]]) -> str:
    """Reconstruct statutes, judgments, or constitutional decisions ordered by sentence number."""
    ordered = sorted(rows, key=safe_sentence_number)
    contents = [content for row in ordered if (content := normalize_text(row.get("내용")))]
    return "\n".join(contents)


def reconstruct_interpretation_text(rows: Sequence[dict[str, Any]]) -> str:
    """Reconstruct legal interpretations while preserving `[section]` headers."""
    ordered = sorted(rows, key=safe_sentence_number)
    result: list[str] = []
    previous_section: str | None = None
    for row in ordered:
        section = normalize_text(row.get("구분"))
        content = normalize_text(row.get("내용"))
        if not content:
            continue
        if section and section != previous_section:
            result.append(f"[{section}]")
            previous_section = section
        result.append(content)
    return "\n".join(result)


def find_safe_boundary(
    chunk: str,
    *,
    boundaries: Sequence[str] = DEFAULT_BOUNDARIES,
    search_window: int = 700,
    include_delimiter_len: bool = True,
) -> int | None:
    """Locate the last sentence/paragraph boundary near the end of `chunk`."""
    search_start = max(0, len(chunk) - search_window)
    tail = chunk[search_start:]
    best_end: int | None = None
    min_pos = 0 if include_delimiter_len else 1

    for delimiter in boundaries:
        position = tail.rfind(delimiter)
        if position < min_pos:
            continue
        offset = len(delimiter) if include_delimiter_len else 1
        candidate_end = search_start + position + offset
        if best_end is None or candidate_end > best_end:
            best_end = candidate_end

    return best_end


def chunk_text(
    text: str,
    chunk_size: int,
    overlap: int,
    *,
    min_chunk_size: int = 200,
    boundaries: Sequence[str] = DEFAULT_BOUNDARIES,
    search_window: int = 700,
    include_delimiter_len: bool = True,
    normalize_input: bool = False,
    keep_short_single: bool = False,
    merge_short_tail: bool = False,
) -> list[str]:
    """Split `text` into overlapping windows respecting Korean sentence/line boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size는 0보다 커야 합니다.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap은 0 이상이며 chunk_size보다 작아야 합니다.")

    if normalize_input:
        text = normalize_text(text)
    if not text:
        return []
    if keep_short_single and len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        raw_chunk = text[start:end]

        if end < text_length:
            boundary = find_safe_boundary(
                raw_chunk,
                boundaries=boundaries,
                search_window=search_window,
                include_delimiter_len=include_delimiter_len,
            )
            min_boundary = min_chunk_size if include_delimiter_len else 1
            if boundary is not None and boundary >= min_boundary:
                raw_chunk = raw_chunk[:boundary]
                end = start + boundary

        chunk = raw_chunk.strip()
        if chunk and (merge_short_tail or len(chunk) >= min_chunk_size):
            chunks.append(chunk)

        if end >= text_length:
            break
        start = max(end - overlap, start + 1)

    if merge_short_tail and len(chunks) >= 2 and len(chunks[-1]) < min_chunk_size:
        tail = chunks.pop()
        if tail not in chunks[-1]:
            chunks[-1] = f"{chunks[-1]}\n{tail}".strip()

    return chunks


def create_chunks(
    documents: Sequence[dict[str, Any]],
    chunk_size: int,
    overlap: int,
    *,
    chunk_fn: Callable[[str, int, int], list[str]],
    chunk_id_fn: Callable[[dict[str, Any], int], str],
    include_source_key: bool = False,
) -> list[dict[str, Any]]:
    """Build chunk records from normalized documents using the domain chunker and id scheme."""
    result: list[dict[str, Any]] = []
    for document in documents:
        chunks = chunk_fn(document["text"], chunk_size, overlap)
        total_chunks = len(chunks)
        for index, chunk in enumerate(chunks):
            record: dict[str, Any] = {
                "chunk_id": chunk_id_fn(document, index),
                "document_id": document["document_id"],
            }
            if include_source_key:
                record["source_key"] = document["source_key"]
            record.update(
                {
                    "legal_domain": document["legal_domain"],
                    "document_type": document["document_type"],
                    "chunk_index": index,
                    "total_chunks": total_chunks,
                    "title": document.get("title"),
                    "authority": document.get("authority"),
                    "date": document.get("date"),
                    "text": chunk,
                    "metadata": document.get("metadata", {}),
                }
            )
            result.append(record)
    return result


def deduplicate_documents(
    documents: Sequence[dict[str, Any]],
    *,
    key_fn: Callable[[dict[str, Any]], tuple[Any, ...]],
) -> list[dict[str, Any]]:
    """Deduplicate documents by `key_fn`, keeping whichever copy has longer text."""
    unique: dict[tuple[Any, ...], dict[str, Any]] = {}
    for document in documents:
        key = key_fn(document)
        existing = unique.get(key)
        if existing is None or len(document["text"]) > len(existing["text"]):
            unique[key] = document
    return list(unique.values())


def deduplicate_qa_records(
    records: Sequence[dict[str, Any]],
    *,
    key_fn: Callable[[dict[str, Any]], tuple[Any, ...]],
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate QA records preserving first-seen order and counting skipped duplicates."""
    seen: set[tuple[Any, ...]] = set()
    result: list[dict[str, Any]] = []
    duplicates = 0
    for qa in records:
        key = key_fn(qa)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        result.append(qa)
    return result, duplicates
