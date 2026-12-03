from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

_PREP_DIR = str(Path(__file__).resolve().parent)
if _PREP_DIR not in sys.path:
    sys.path.insert(0, _PREP_DIR)

import common  # noqa: E402


# ============================================================
# 기본 설정
# ============================================================

DEFAULT_CHUNK_SIZE = 3500
DEFAULT_CHUNK_OVERLAP = 400
MIN_CHUNK_SIZE = 200


LEGAL_DOMAINS = {
    "civil": "civil",
    "criminal": "criminal",
    "administrative": "administrative",
    "intellectual_property": "intellectual_property",
}


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# JSON / Text Utility
# ============================================================

def read_json(path: Path) -> dict[str, Any] | None:
    return common.read_json(path, log=logger)


write_jsonl = common.write_jsonl
normalize_text = common.normalize_text
normalize_sentences = common.normalize_sentences


# ============================================================
# Legal Domain 감지
# ============================================================

def detect_legal_domain(
    path: Path,
) -> str | None:
    """
    폴더 이름 기준 법 분야 판별.

    예:
    data/raw/aihub/civil/file.json
    -> civil
    """

    path_parts = {
        part.lower()
        for part in path.parts
    }

    for folder_name, domain in LEGAL_DOMAINS.items():

        if folder_name in path_parts:
            return domain

    return None


# ============================================================
# 판결문 parser
# doc_class = 1
# ============================================================

def extract_judgment(
    data: dict[str, Any],
    legal_domain: str,
) -> dict[str, Any] | None:

    info = data.get("info", {})
    taskinfo = data.get("taskinfo", {})

    doc_id = info.get("doc_id")

    if not doc_id:
        return None

    text = normalize_sentences(
        taskinfo.get(
            "sentences",
            [],
        )
    )

    if not text:
        return None

    return {
        "document_id": str(doc_id),

        "legal_domain": legal_domain,

        "document_type": "judgment",

        "title": info.get(
            "casenames"
        ),

        "authority": info.get(
            "normalized_court"
        ),

        "date": info.get(
            "announce_date"
        ),

        "text": text,

        "metadata": {
            "source": "AIHub",

            "doc_class": info.get(
                "doc_class"
            ),

            "case_type": info.get(
                "casetype"
            ),

            "source_task_type": info.get(
                "taskType"
            ),

            "instruction_case": taskinfo.get(
                "instruction_case"
            ),
        },
    }


# ============================================================
# 법령 parser
# doc_class = 2
# ============================================================

def extract_statute(
    data: dict[str, Any],
    legal_domain: str,
) -> dict[str, Any] | None:

    info = data.get("info", {})
    taskinfo = data.get("taskinfo", {})

    statute_name = info.get(
        "statute_name"
    )

    effective_date = info.get(
        "effective_date"
    )

    if not statute_name:
        return None

    text = normalize_sentences(
        taskinfo.get(
            "sentences",
            "",
        )
    )

    if not text:
        return None

    # 법령 데이터에는 doc_id가 없으므로
    # statute_name + effective_date 기반으로 내부 ID 생성
    document_id = (
        f"statute::{statute_name}"
        f"::{effective_date or 'unknown'}"
    )

    return {
        "document_id": document_id,

        "legal_domain": legal_domain,

        "document_type": "statute",

        "title": statute_name,

        "authority": None,

        "date": effective_date,

        "text": text,

        "metadata": {
            "source": "AIHub",

            "doc_class": info.get(
                "doc_class"
            ),

            "statute_type": info.get(
                "statute_type"
            ),

            "statute_abbrv": info.get(
                "statute_abbrv"
            ),

            "statute_category": info.get(
                "statute_category"
            ),

            "proclamation_date": info.get(
                "proclamation_date"
            ),

            "source_task_type": info.get(
                "taskType"
            ),

            "instruction_case": taskinfo.get(
                "instruction_case"
            ),
        },
    }


# ============================================================
# 심결례 / 결정례 parser
# doc_class = 3
# ============================================================

def extract_decision(
    data: dict[str, Any],
    legal_domain: str,
) -> dict[str, Any] | None:

    info = data.get("info", {})
    taskinfo = data.get("taskinfo", {})

    doc_id = info.get(
        "doc_id"
    )

    if not doc_id:
        return None

    text = normalize_sentences(
        taskinfo.get(
            "sentences",
            [],
        )
    )

    if not text:
        return None

    return {
        "document_id": str(doc_id),

        "legal_domain": legal_domain,

        "document_type": "decision",

        "title": None,

        # 예:
        # 국가인권위원회
        "authority": info.get(
            "document_type"
        ),

        "date": info.get(
            "decision_date"
        ),

        "text": text,

        "metadata": {
            "source": "AIHub",

            "doc_class": info.get(
                "doc_class"
            ),

            "result": info.get(
                "result"
            ),

            "source_task_type": info.get(
                "taskType"
            ),

            "instruction_case": taskinfo.get(
                "instruction_case"
            ),
        },
    }

# ============================================================
# 유권해석 / 질의회시 parser
# doc_class = 4
# ============================================================

def extract_legal_interpretation(
    data: dict[str, Any],
    legal_domain: str,
) -> dict[str, Any] | None:

    info = data.get("info", {})
    taskinfo = data.get("taskinfo", {})

    doc_id = info.get("doc_id")

    if not doc_id:
        return None

    text = normalize_sentences(
        taskinfo.get(
            "sentences",
            [],
        )
    )

    if not text:
        return None

    return {
        "document_id": str(doc_id),

        "legal_domain": legal_domain,

        "document_type": "legal_interpretation",

        "title": info.get(
            "title"
        ),

        # 예:
        # 고용노동부
        "authority": info.get(
            "response_institute"
        ),

        "date": info.get(
            "response_date"
        ),

        "text": text,

        "metadata": {
            "source": "AIHub",

            "doc_class": info.get(
                "doc_class"
            ),

            "response_institute": info.get(
                "response_institute"
            ),

            "response_date": info.get(
                "response_date"
            ),

            "source_task_type": info.get(
                "taskType"
            ),

            "instruction_case": taskinfo.get(
                "instruction_case"
            ),
        },
    }

# ============================================================
# Unknown document fallback
# ============================================================

def extract_unknown_document(
    data: dict[str, Any],
    legal_domain: str,
) -> dict[str, Any] | None:

    info = data.get("info", {})
    taskinfo = data.get("taskinfo", {})

    text = normalize_sentences(
        taskinfo.get(
            "sentences",
            "",
        )
    )

    if not text:
        return None

    doc_id = (
        info.get("doc_id")
        or info.get("statute_name")
    )

    if not doc_id:
        return None

    return {
        "document_id": str(doc_id),

        "legal_domain": legal_domain,

        "document_type": "legal_document",

        "title": (
            info.get("casenames")
            or info.get("statute_name")
        ),

        "authority": (
            info.get("normalized_court")
            or info.get("document_type")
        ),

        "date": (
            info.get("announce_date")
            or info.get("decision_date")
            or info.get("effective_date")
        ),

        "text": text,

        "metadata": {
            "source": "AIHub",

            "doc_class": info.get(
                "doc_class"
            ),

            "source_task_type": info.get(
                "taskType"
            ),
        },
    }


# ============================================================
# Dispatcher
# ============================================================

def extract_document(
    data: dict[str, Any],
    legal_domain: str,
) -> dict[str, Any] | None:

    info = data.get("info", {})

    doc_class = str(
        info.get(
            "doc_class",
            "",
        )
    )

    if doc_class == "1":

        return extract_judgment(
            data,
            legal_domain,
        )

    if doc_class == "2":

        return extract_statute(
            data,
            legal_domain,
        )

    if doc_class == "3":

        return extract_decision(
            data,
            legal_domain,
        )

    if doc_class == "4":

        return extract_legal_interpretation(
            data,
            legal_domain,
        )

    logger.warning(
        "알 수 없는 doc_class: %s",
        doc_class,
    )

    return extract_unknown_document(
        data,
        legal_domain,
    )


# ============================================================
# QA 추출
# ============================================================

def extract_qa(
    data: dict[str, Any],
    legal_domain: str,
    document: dict[str, Any] | None,
) -> dict[str, Any] | None:

    taskinfo = data.get(
        "taskinfo",
        {}
    )

    question = taskinfo.get(
        "input"
    )

    answer = taskinfo.get(
        "output"
    )

    if not isinstance(
        question,
        str,
    ):
        return None

    if not isinstance(
        answer,
        str,
    ):
        return None

    question = normalize_text(
        question
    )

    answer = normalize_text(
        answer
    )

    if not question or not answer:
        return None

    document_id = None
    document_type = None

    if document:

        document_id = document.get(
            "document_id"
        )

        document_type = document.get(
            "document_type"
        )

    return {
        "document_id": document_id,

        "legal_domain": legal_domain,

        "document_type": document_type,

        "question": question,

        "answer": answer,

        "metadata": {
            "source": "AIHub",
        },
    }


# ============================================================
# Chunking
# ============================================================

def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    return common.chunk_text(
        text,
        chunk_size,
        overlap,
        min_chunk_size=MIN_CHUNK_SIZE,
        boundaries=common.DEFAULT_BOUNDARIES,
        search_window=700,
        include_delimiter_len=False,
    )


def create_chunks(documents: list[dict[str, Any]], chunk_size: int, overlap: int) -> list[dict[str, Any]]:
    return common.create_chunks(
        documents,
        chunk_size,
        overlap,
        chunk_fn=chunk_text,
        chunk_id_fn=lambda doc, index: f"{doc['document_id']}_chunk_{index:04d}",
    )


# ============================================================
# 중복 제거
# ============================================================

def deduplicate_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return common.deduplicate_documents(
        documents,
        key_fn=lambda doc: (doc["legal_domain"], doc["document_type"], doc["document_id"]),
    )


def deduplicate_qa(qa_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result, _ = common.deduplicate_qa_records(
        qa_records,
        key_fn=lambda qa: (qa.get("legal_domain"), qa.get("document_type"), qa.get("document_id"), qa.get("question"), qa.get("answer")),
    )
    return result


# ============================================================
# Main preprocessing
# ============================================================

def preprocess(
    input_dir: Path,
    output_dir: Path,
    chunk_size: int,
    overlap: int,
) -> None:

    json_files = list(
        input_dir.rglob(
            "*.json"
        )
    )

    logger.info(
        "발견된 JSON 파일: %d",
        len(json_files),
    )

    raw_documents = []
    qa_records = []

    failed_files = 0
    unknown_domain_files = 0
    unknown_doc_class_files = 0

    document_type_count = {}

    domain_count = {
        domain: 0
        for domain
        in LEGAL_DOMAINS.values()
    }

    # ========================================================
    # 전체 JSON 처리
    # ========================================================

    for index, path in enumerate(
        json_files,
        start=1,
    ):

        legal_domain = (
            detect_legal_domain(
                path
            )
        )

        if legal_domain is None:

            logger.warning(
                "법 분야 감지 실패: %s",
                path,
            )

            unknown_domain_files += 1
            continue

        domain_count[
            legal_domain
        ] += 1

        data = read_json(
            path
        )

        if data is None:

            failed_files += 1
            continue

        info = data.get(
            "info",
            {}
        )

        doc_class = str(
            info.get(
                "doc_class",
                "",
            )
        )

        if doc_class not in {
            "1",
            "2",
            "3",
            "4",
        }:

            unknown_doc_class_files += 1

        document = extract_document(
            data=data,
            legal_domain=legal_domain,
        )

        if document:

            raw_documents.append(
                document
            )

            doc_type = document[
                "document_type"
            ]

            document_type_count[
                doc_type
            ] = (
                document_type_count.get(
                    doc_type,
                    0,
                )
                + 1
            )

        qa = extract_qa(
            data=data,
            legal_domain=legal_domain,
            document=document,
        )

        if qa:

            qa_records.append(
                qa
            )

        if (
            index % 5000
            == 0
        ):

            logger.info(
                "%d / %d 처리 완료",
                index,
                len(json_files),
            )

    # ========================================================
    # 중복 제거
    # ========================================================

    documents = (
        deduplicate_documents(
            raw_documents
        )
    )

    qa_records = (
        deduplicate_qa(
            qa_records
        )
    )

    logger.info(
        "Raw document records: %d",
        len(raw_documents),
    )

    logger.info(
        "Unique documents: %d",
        len(documents),
    )

    logger.info(
        "QA pairs: %d",
        len(qa_records),
    )

    # ========================================================
    # Chunk 생성
    # ========================================================

    logger.info(
        "Chunk 생성 시작..."
    )

    chunks = create_chunks(
        documents=documents,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    logger.info(
        "생성된 chunk: %d",
        len(chunks),
    )

    # ========================================================
    # 저장
    # ========================================================

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_jsonl(
        output_dir
        / "documents.jsonl",
        documents,
    )

    write_jsonl(
        output_dir
        / "chunks.jsonl",
        chunks,
    )

    write_jsonl(
        output_dir
        / "qa.jsonl",
        qa_records,
    )

    # ========================================================
    # Stats
    # ========================================================

    processed_document_type_count = {}

    for document in documents:

        document_type = document[
            "document_type"
        ]

        processed_document_type_count[
            document_type
        ] = (
            processed_document_type_count.get(
                document_type,
                0,
            )
            + 1
        )

    processed_domain_count = {}

    for document in documents:

        domain = document[
            "legal_domain"
        ]

        processed_domain_count[
            domain
        ] = (
            processed_domain_count.get(
                domain,
                0,
            )
            + 1
        )

    stats = {
        "input_json_files": (
            len(json_files)
        ),

        "failed_json_files": (
            failed_files
        ),

        "unknown_domain_files": (
            unknown_domain_files
        ),

        "unknown_doc_class_files": (
            unknown_doc_class_files
        ),

        "raw_document_records": (
            len(raw_documents)
        ),

        "unique_documents": (
            len(documents)
        ),

        "qa_pairs": (
            len(qa_records)
        ),

        "chunks": (
            len(chunks)
        ),

        "chunk_size": (
            chunk_size
        ),

        "chunk_overlap": (
            overlap
        ),

        "input_files_by_domain": (
            domain_count
        ),

        "documents_by_domain": (
            processed_domain_count
        ),

        "documents_by_type": (
            processed_document_type_count
        ),
    }

    with (
        output_dir
        / "stats.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            stats,
            f,
            ensure_ascii=False,
            indent=2,
        )

    logger.info(
        "전처리 완료"
    )

    logger.info(
        json.dumps(
            stats,
            ensure_ascii=False,
            indent=2,
        )
    )


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "AI Hub 법률 QA 데이터 "
            "통합 RAG 전처리"
        )
    )

    parser.add_argument(
        "--input-dir",
        required=True,
        type=Path,
        help=(
            "AI Hub raw 데이터 "
            "최상위 경로"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=Path(
            "data/processed"
        ),
        type=Path,
    )

    parser.add_argument(
        "--chunk-size",
        default=DEFAULT_CHUNK_SIZE,
        type=int,
    )

    parser.add_argument(
        "--chunk-overlap",
        default=DEFAULT_CHUNK_OVERLAP,
        type=int,
    )

    args = parser.parse_args()

    preprocess(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        overlap=args.chunk_overlap,
    )


if __name__ == "__main__":
    main()
