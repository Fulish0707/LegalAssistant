"""rag.answer_court_standard: the court's standard is asked for before the analysis and shown first."""

import json

from legal_rag.config import Settings
from legal_rag.llm import FakeChatModel
from legal_rag.llm.prompts import load_prompt
from legal_rag.rag.generator import Generator
from legal_rag.schemas import LegalAnswer, StandardFirstAnswer
from tests.legal_rag.unit.test_verification import _answer, _bundle


def _standard_answer(standard: str, summary: str = "임대인은 보증금을 돌려줘야 합니다.") -> str:
    fields = _answer().model_dump(mode="json")
    fields.update(court_standard=standard, summary=summary)
    return json.dumps({k: fields[k] for k in StandardFirstAnswer.model_fields if k in fields}, ensure_ascii=False)


def test_flag_off_keeps_the_served_schema_and_prompt():
    assert Settings().rag.answer_court_standard is False
    model = FakeChatModel({"LegalAnswer": [_answer()]})
    Generator(model).generate("q", _bundle())
    assert model.calls[0].response_schema is LegalAnswer
    assert model.calls[0].messages[0].content == load_prompt("answer_system")


def test_flag_on_asks_for_the_standard_before_the_analysis_and_shows_it_first():
    model = FakeChatModel({"StandardFirstAnswer": [_standard_answer("임대차가 끝나면 보증금 반환과 집 비우기는 동시에 이행합니다.")]})
    answer = Generator(model, court_standard=True).generate("q", _bundle())
    call = model.calls[0]
    assert call.response_schema is StandardFirstAnswer
    order = list(StandardFirstAnswer.model_json_schema()["properties"])
    assert order.index("court_standard") < order.index("analysis") < order.index("summary")
    assert call.messages[0].content == load_prompt("answer_system") + "\n\n" + load_prompt("answer_court_standard")
    assert isinstance(answer, LegalAnswer)
    assert answer.summary == "임대차가 끝나면 보증금 반환과 집 비우기는 동시에 이행합니다.\n\n임대인은 보증금을 돌려줘야 합니다."


def test_empty_or_repeated_standard_leaves_the_summary_alone():
    for standard, summary in (("", "결론입니다."), ("  ", "결론입니다."), ("기준입니다.", "기준입니다. 그래서 결론입니다.")):
        answer = StandardFirstAnswer.model_validate_json(_standard_answer(standard, summary)).to_answer()
        assert answer.summary == summary
