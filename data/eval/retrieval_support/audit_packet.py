"""PLAN4 A1: question + reference answer packets for the reference audit.

usage (repo root): .venv/bin/python data/eval/retrieval_support/audit_packet.py OUT_DIR
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support_judge as sj  # noqa: E402

SEED, CHUNK = 20261130, 30
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
items = [(s, r) for s in ("formal", "everyday") for r in sj.jl(sj.EA / "runs" / s / "answer_pairs.jsonl")]
random.Random(SEED).shuffle(items)
HEADER = """# 참조 답 점검 패킷 {n}

각 항목은 법률 질문 하나와, 평가에서 정답으로 쓰는 참조 답 하나다. 참조 답의 법적 정확성을 따지지 말고, 질문과 답이 맞물리는지만 본다.

항목마다 아래 두 칸을 정해 JSON 한 줄로 쓴다.
- answers: 참조 답이 질문이 묻는 것에 답하는가. 질문이 "~할 수 있나요?"인데 다른 쟁점을 말하거나 판결 절차만 말하면 no. yes / no
- general: 질문한 사람이 자기 상황에 쓸 수 있는 결론인가. 특정 사건의 사실관계에만 해당하는 결론("원심 판단은 적법하다", "이 사건 처분은 위법하다", 특정 당사자 이름·금액에 묶인 결론)이면 no. 조건을 붙인 일반 결론은 yes. yes / no

형식: {{"item": "A001", "answers": "...", "general": "..."}}
"""
key, blocks = {}, []
for num, (s, r) in enumerate(items, 1):
    aid = f"A{num:03d}"
    key[aid] = {"set": s, "key": r["key"]}
    blocks.append(f"## {aid}\n\n**질문:** {r['question']}\n\n**참조 답:** {r['reference']}\n")
for i in range(0, len(blocks), CHUNK):
    (out / f"packet-{i // CHUNK + 1:02d}.md").write_text(HEADER.format(n=i // CHUNK + 1) + "\n\n" + "\n---\n\n".join(blocks[i:i + CHUNK]), encoding="utf-8")
(out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{len(items)} items -> {(len(items) + CHUNK - 1) // CHUNK} packets in {out}")
