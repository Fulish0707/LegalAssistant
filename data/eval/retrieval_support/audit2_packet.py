"""PLAN6 1: question + reference answer + source evidence packets for the content audit of eval-set v2.

usage (repo root): .venv/bin/python data/eval/retrieval_support/audit2_packet.py OUT_DIR
"""
import ast
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support_judge as sj  # noqa: E402

SEED, CHUNK = 20261201, 15
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
pairs = {(s, r["key"]): r for s in ("formal", "everyday") for r in sj.jl(sj.EA / "runs" / s / "answer_pairs.jsonl")}
items = [(r["set"], r["key"]) for r in json.load(open(HERE / "runs/audit/kept.json", encoding="utf-8"))]
random.Random(SEED).shuffle(items)


def evidence(raw) -> list[str]:
    if isinstance(raw, str):
        raw = ast.literal_eval(raw)
    return [str(x) for x in raw]


HEADER = """# 참조 답 출처 대조 패킷 {n}

각 항목은 법률 질문 하나, 평가에서 정답으로 쓰는 참조 답, 그 참조 답을 만들 때 쓴 출처 근거(판결문·해석례·조문 발췌)다. 근거를 끝까지 읽는다. 법을 따로 아는 대로 판단하지 말고, 이 근거와 맞는지만 본다.

항목마다 아래 두 칸을 정해 JSON 한 줄로 쓴다.
- supports: 출처 근거가 참조 답의 핵심 결론을 말하거나 바로 뒷받침하는가. 결론이 근거와 반대이거나, 당사자 주장을 법원 판단처럼 적었거나, 근거에 없는 핵심 결론이나 조건을 지어냈으면 no. yes / no
- answers: 근거에 비추어 참조 답이 질문에 대한 답이 되는가. 근거는 질문과 다른 상황(다른 요건, 다른 당사자 관계, 다른 쟁점)을 다루는데 참조 답이 그것을 질문에 그대로 옮겼거나, 근거가 붙인 중요한 조건을 빼서 질문한 사람을 오도하면 no. yes / no

형식: {{"item": "C001", "supports": "...", "answers": "..."}}
"""
key, blocks = {}, []
for num, item in enumerate(items, 1):
    cid = f"C{num:03d}"
    p = pairs[item]
    key[cid] = {"set": item[0], "key": item[1]}
    ev = "\n\n".join(f"[근거 {i}]\n{t}" for i, t in enumerate(evidence(p["evidence"]), 1))
    blocks.append(f"## {cid}\n\n**질문:** {p['question']}\n\n**참조 답:** {p['reference']}\n\n### 출처 근거\n\n{ev}\n")
for i in range(0, len(blocks), CHUNK):
    (out / f"packet-{i // CHUNK + 1:02d}.md").write_text(HEADER.format(n=i // CHUNK + 1) + "\n\n" + "\n\n---\n\n".join(blocks[i:i + CHUNK]), encoding="utf-8")
(out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(items)} items -> {(len(items) + CHUNK - 1) // CHUNK} packets in {out}")
