"""PLAN 1-2: sample unused judgments and write the writer packets.

usage (repo root): .venv/bin/python data/eval/caselaw_v1/sample.py OUT_DIR [--skip N]
--skip N ignores the first N per corpus (the top-up round of PLAN 4 uses the next ranks).
Writes OUT_DIR/docs.jsonl (id, corpus, title, authority, text), OUT_DIR/writer-NN.md, OUT_DIR/writer_key.json.
"""
import argparse
import hashlib
import heapq
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEED, PER, LO, HI, PACK = 20261202, 50, 3000, 20000, 10
CORPORA = ("criminal-v1", "civil-v1", "administrative-v1", "ip-v1")
ID_RE = re.compile(r"[가-힣]+-\d{2,4}[가-힣]{1,4}\d+")
# Whole-corpus QA pools list every document; they are not evaluation use (PLAN amendment 1).
POOLS = {f"{c}.jsonl" for c in CORPORA} | {"criminal-sample-v1.jsonl", "ip-sample-v1.jsonl"}


def scan(base: Path, skip_pools: bool) -> set[str]:
    seen: set[str] = set()
    for f in base.rglob("*"):
        if not f.is_file() or f.suffix not in (".jsonl", ".json", ".md", ".csv", ".txt"):
            continue
        if skip_pools and f.parent == base and f.name in POOLS:
            continue
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                seen.update(ID_RE.findall(line))
    return seen


def used_ids() -> set[str]:
    return scan(ROOT / "data/eval", skip_pools=True)


ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--skip", type=int, default=0)
ap.add_argument("--per", type=int, default=PER)
args = ap.parse_args()
PER = args.per
out = Path(args.out)
out.mkdir(parents=True, exist_ok=False)
used = used_ids()
trained = scan(ROOT / "data/training", skip_pools=False)
print(f"ids seen in evaluations: {len(used)}; in training data: {len(trained)}")
picked = []
for corpus in CORPORA:
    heap: list = []
    eligible = 0
    with open(ROOT / "data/processed" / corpus / "documents.jsonl", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            t = d.get("text") or ""
            if d.get("document_type") != "judgment" or not LO <= len(t) <= HI or "판단" not in t or d["id"] in used:
                continue
            eligible += 1
            h = hashlib.sha256(f"{SEED}:{d['id']}".encode()).hexdigest()
            heap.append((h, d["id"], (d.get("metadata") or {}).get("original", {}), t))
            if len(heap) > 4 * (args.skip + PER):
                heap = heapq.nsmallest(args.skip + PER, heap)
    chosen = heapq.nsmallest(args.skip + PER, heap)[args.skip:]
    print(f"{corpus}: eligible {eligible}, chosen {len(chosen)}")
    for h, did, meta, t in chosen:
        picked.append({"id": did, "corpus": corpus, "title": meta.get("title") or "", "authority": meta.get("authority") or "",
                       "in_training": did in trained, "text": t})
with open(out / "docs.jsonl", "w", encoding="utf-8") as fh:
    for d in picked:
        fh.write(json.dumps(d, ensure_ascii=False) + "\n")

HEADER = """# 판례 문항 작성 패킷 {n}

각 항목은 판결문 하나다. 판결문을 끝까지 읽고, 항목마다 JSON 한 줄을 쓴다.

- quote: 법원이 스스로 판단한 부분에서, 이 사건 밖에도 적용되는 법리나 판단 기준을 말하는 문장을 판결문에서 글자 그대로 40~400자 옮긴다. 당사자 주장, 원심 판단의 요약, 법원이 배척한 논리는 안 된다. 사실관계만 적은 문장도 안 된다.
- core: 인용을 일반 결론 한 문장으로 옮긴다. 인용에 없는 조건이나 결론을 더하지 않는다. 당사자 이름, 금액, 날짜를 쓰지 않는다.
- question: 법을 모르는 일반인이 자기 상황을 말하며 묻는 질문 한두 문장. core가 그 질문의 답이 되어야 한다. 사건번호, 법원 이름, 인용의 긴 구절을 그대로 쓰지 않는다. 평소 말투로 쓴다.
- 이 판결문에 일반 법리가 없으면 {{"item": "W001", "skip": true}}만 쓴다.

형식: {{"item": "W001", "quote": "...", "core": "...", "question": "..."}}
"""
key = {}
blocks = []
for num, d in enumerate(picked, 1):
    wid = f"W{num + 1000 * (args.skip > 0):03d}"
    key[wid] = d["id"]
    blocks.append(f"## {wid}\n\n### 판결문 · {d['title']} ({d['authority']})\n\n{d['text']}\n")
for i in range(0, len(blocks), PACK):
    (out / f"writer-{i // PACK + 1:02d}.md").write_text(HEADER.format(n=i // PACK + 1) + "\n\n" + "\n\n---\n\n".join(blocks[i:i + PACK]), encoding="utf-8")
(out / "writer_key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(picked)} documents -> {(len(blocks) + PACK - 1) // PACK} writer packets in {out}")
