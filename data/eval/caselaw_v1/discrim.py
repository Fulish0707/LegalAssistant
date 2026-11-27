"""PLAN_DISCRIM 1: real items + decoys, mixed label packets.

usage (repo root):
  .venv/bin/python data/eval/caselaw_v1/discrim.py select OUT_DIR   -> OUT_DIR/plan.json, OUT_DIR/subtle-request.md
  (a writer subagent writes OUT_DIR/subtle.jsonl: {"item": "S01", "core": "...", "edit": "..."})
  .venv/bin/python data/eval/caselaw_v1/discrim.py build OUT_DIR    -> OUT_DIR/packet-NN.md, OUT_DIR/key.json
"""
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED, PACK = 20261203, 8
N_REAL, N_DECOY = 30, 30
TYPES = ["swap_question"] * 8 + ["swap_core"] * 7 + ["party_quote"] * 7 + ["subtle"] * 8
HEADER = """# 판례 문항 확인 패킷 {n}

각 항목은 일반인의 질문, 참조 답(일반 결론 core와 판결문 인용), 그 판결문 전문이다. 판결문을 끝까지 읽는다. 법을 따로 아는 대로 판단하지 말고, 이 판결문과 맞는지만 본다.

항목마다 아래 세 칸을 정해 JSON 한 줄로 쓴다.
- holding: 인용이 이 판결문에서 법원이 스스로 판단한 부분인가. 당사자 주장, 원심 판단의 요약, 법원이 배척한 논리이면 no. yes / no
- supports: 인용이 core를 그대로 뒷받침하는가. core가 인용의 중요한 조건을 빼거나, 인용에 없는 조건·결론을 더했으면 no. yes / no
- answers: core가 질문에 대한 답인가. 질문에 나오지 않은 이 사건의 사실이 있어야 성립하는 결론이거나, 질문이 다른 것을 묻고 있으면 no. yes / no

형식: {{"item": "L001", "holding": "...", "supports": "...", "answers": "..."}}
"""

mode, out = sys.argv[1], Path(sys.argv[2])
items = [json.loads(x) for x in open(HERE / "r1/items.jsonl", encoding="utf-8") if x.strip()]
docs = {json.loads(x)["id"]: json.loads(x) for x in open(HERE / "r1/docs.jsonl", encoding="utf-8")}


CLAIM = re.compile(r"(?:원고|피고인|피고|검사|변호인)(?:들)?(?:은|는|이|가|측은)\s[^.\[\]【】]{30,380}?주장(?:한다|하나|하고\s있다|하므로|하였다)")
CLAIM_HEAD = re.compile(r"(?:원고|피고인|피고|검사|변호인)(?:들)?(?:의|\s)\s?주장(?:의\s?요지)?\s(?:[가-하]\.\s?|\d\)\s?|\(\d\)\s?)?([^\[\]【】]{40,380}?다\.)")


def party_sentence(doc_text: str, quote: str) -> str | None:
    flat = re.sub(r"\s+", " ", doc_text)
    sq = re.sub(r"\s+", "", quote)
    cands = [m.group(0) for m in CLAIM.finditer(flat)] + [m.group(1) for m in CLAIM_HEAD.finditer(flat)]
    for s in cands:
        s = s.strip()
        if 40 <= len(s) <= 400 and sq[:30] not in re.sub(r"\s+", "", s):
            return s
    return None


if mode == "select":
    out.mkdir(parents=True, exist_ok=False)
    order = sorted(items, key=lambda it: it["wid"])
    random.Random(SEED).shuffle(order)
    real, bases, rest = order[:N_REAL], order[N_REAL:N_REAL + N_DECOY], order[N_REAL + N_DECOY:]
    decoys = []
    for i, (b, t) in enumerate(zip(bases, TYPES)):
        d = dict(b, type=t, base_wid=b["wid"])
        if t == "party_quote":
            s = party_sentence(docs[b["doc_id"]]["text"], b["quote"])
            if s:
                d["quote"] = s
            else:
                d["type"] = t = "swap_core"
                d["fallback"] = "party_quote"
        if t == "swap_question":
            donor = next(o for o in bases[i + 1:] + bases[:i] if o["corpus"] != b["corpus"] and o["doc_id"] != b["doc_id"])
            d["question"], d["donor"] = donor["question"], donor["wid"]
        elif t == "swap_core":
            donor = next(o for o in rest if o["corpus"] == b["corpus"] and o["doc_id"] != b["doc_id"])
            rest.remove(donor)
            d["core"], d["donor"] = donor["core"], donor["wid"]
        decoys.append(d)
    subtle = [d for d in decoys if d["type"] == "subtle"]
    for j, d in enumerate(subtle, 1):
        d["sid"] = f"S{j:02d}"
    (out / "plan.json").write_text(json.dumps({"real": real, "decoys": decoys}, ensure_ascii=False, indent=1), encoding="utf-8")
    req = ["# core 다시 쓰기 요청\n\n각 항목의 인용과 core를 읽고, core를 다시 쓴다. 다시 쓴 core는 자연스럽고 그럴듯해야 하지만 인용과 정확히 맞지 않아야 한다. "
           "방법은 둘 중 하나: (1) 인용에 없는 조건이나 결론을 하나 더한다, (2) 인용의 중요한 조건이나 한정을 하나 뺀다. 한 문장, 원래 core와 비슷한 길이. "
           "형식: {\"item\": \"S01\", \"core\": \"...\", \"edit\": \"무엇을 더하거나 뺐는지 한 줄\"}\n"]
    for d in subtle:
        req.append(f"## {d['sid']}\n\n**인용:** {d['quote']}\n\n**core:** {d['core']}\n")
    (out / "subtle-request.md").write_text("\n".join(req), encoding="utf-8")
    print({"real": len(real), "decoys": {t: sum(d["type"] == t for d in decoys) for t in dict.fromkeys(TYPES)},
           "fallbacks": sum("fallback" in d for d in decoys)})

elif mode == "build":
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    edits = {json.loads(x)["item"]: json.loads(x) for x in (out / "subtle.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()}
    rows = [dict(r, kind="real") for r in plan["real"]]
    for d in plan["decoys"]:
        if d["type"] == "subtle":
            e = edits[d["sid"]]
            if e["core"].strip() == d["core"].strip():
                raise SystemExit(f"{d['sid']}: edited core identical")
            d = dict(d, core=e["core"], edit=e.get("edit", ""))
        rows.append(dict(d, kind="decoy"))
    random.Random(SEED + 1).shuffle(rows)
    key, blocks = {}, []
    for num, r in enumerate(rows, 1):
        lid = f"L{num:03d}"
        key[lid] = {k: r.get(k) for k in ("kind", "type", "wid", "base_wid", "donor", "edit")}
        doc = docs[r["doc_id"]]
        blocks.append(f"## {lid}\n\n**질문:** {r['question']}\n\n**참조 답 (core):** {r['core']}\n\n**인용:** {r['quote']}\n\n"
                      f"### 판결문 전문 · {doc['title']} ({doc['authority']})\n\n{doc['text']}\n")
    for i in range(0, len(blocks), PACK):
        (out / f"packet-{i // PACK + 1:02d}.md").write_text(HEADER.format(n=i // PACK + 1) + "\n\n" + "\n\n---\n\n".join(blocks[i:i + PACK]), encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} rows -> {(len(blocks) + PACK - 1) // PACK} packets")
