"""Turn a follow-up into a question that stands alone, so retrieval and reranking can use it.

"그 신청은 어디에 하나요?" retrieved as written returns unrelated chunks (reranker scores 0.01-0.02,
2026-10-05), and so does a user's bare answer to a clarification question. With earlier turns the
question is rewritten once; without them the message is returned untouched and the model is not called.

The rewrite becomes the first search query and the rerank query, so a rewrite holding a fact the
conversation does not (a date or amount the user never gave, an article no turn named) is not used:
the user's own words from the window are joined instead (data/eval/condense_facts).
"""

from __future__ import annotations

import re

from legal_rag.llm import ChatModel, Message
from legal_rag.llm.cancel import TurnCancelled
from legal_rag.llm.prompts import load_prompt
from legal_rag.schemas import StandaloneQuestion, Turn
from legal_rag.textutil.refs import extract_case_refs, extract_statute_refs
from legal_rag.verification.quantities import Quantity, extract_quantities

from .conversation import render_turns

MAX_QUESTION_CHARS = 1000  # a longer "question" is the model answering or looping, not asking


class QueryCondenser:
    def __init__(self, model: ChatModel, *, history_turns: int = 4) -> None:
        self.model = model
        self.history_turns = history_turns

    def condense(self, message: str, history: list[Turn]) -> str:
        recent = history[-self.history_turns :] if self.history_turns > 0 else []
        if not recent:
            return message
        prompt = "\n".join(["이전 대화:", *render_turns(recent), "", f"현재 질문: {message}"])
        try:
            response = self.model.generate(
                [Message(role="system", content=load_prompt("condense_system")), Message(role="user", content=prompt)],
                response_schema=StandaloneQuestion,
                temperature=0.0,
            )
        except TurnCancelled:
            raise
        except Exception:  # the unchanged message is always a usable query
            return message
        question = response.parsed.question.strip() if isinstance(response.parsed, StandaloneQuestion) else ""
        if not question or len(question) > MAX_QUESTION_CHARS:
            return message
        users = [turn.content for turn in recent if turn.role == "user"] + [message]
        window = [turn.content for turn in recent] + [message]
        if invented_facts(question, users=users, window=window):
            return " ".join(text.strip() for text in users if text.strip())
        return question


def _span_grounded_in_user(question: str, q: Quantity, user_squashed: str) -> bool:
    """Check whether quantity `q` appears verbatim in `user_squashed` without digit-substring leaks."""
    raw_squashed = "".join(question[q.start : q.end].split())
    if not raw_squashed:
        return False
    # A shortened month-day date ("10월 1일" from "2025년 10월 1일") parses `q` as "1일" right after "10월".
    if raw_squashed.endswith("일"):
        month_prefix = re.search(r"(\d{1,2}\s*월\s*)$", question[: q.start])
        if month_prefix:
            month_day = "".join((month_prefix.group(1) + question[q.start : q.end]).split())
            return bool(re.search(r"(?<![0-9])" + re.escape(month_day) + r"(?![0-9])", user_squashed))
        left = r"(?<![0-9월])"
    else:
        left = r"(?<![0-9])" if raw_squashed[0].isdigit() else ""
    right = r"(?![0-9])" if raw_squashed[-1].isdigit() else ""
    return bool(re.search(left + re.escape(raw_squashed) + right, user_squashed))


def invented_facts(question: str, *, users: list[str], window: list[str]) -> list[str]:
    """Facts in `question` the conversation does not hold: a date, period, amount, count or rate the
    user never gave (the model writes the prompt's example date, or "2023년 3월에 500만원" for a loan
    of no stated amount), or an article or case number in no turn of the window."""
    user_text = "\n".join(users)
    # Read the user leniently, so the check only misses: "석 달째" is a duration here, not an ordinal,
    # and a quantity written identically to the user's ("10월 1일" of "2025년 10월 1일") is theirs.
    user_keys = {q.key for q in extract_quantities(user_text.replace("째", ""))}
    user_squashed = "".join(user_text.split())
    invented = [
        q.value
        for q in extract_quantities(question)
        if q.key not in user_keys and not _span_grounded_in_user(question, q, user_squashed)
    ]
    window_text = "\n".join(window)
    window_refs = extract_statute_refs(window_text)
    articles = {ref.article for ref in window_refs}
    laws = {ref.law_name for ref in window_refs if ref.law_name}
    for ref in extract_statute_refs(question):
        if ref.article not in articles or (ref.law_name is not None and ref.law_name not in laws and ref.law_name not in window_text):
            invented.append(ref.render())
    cases = set(extract_case_refs(window_text))
    invented += [case for case in extract_case_refs(question) if case not in cases]
    return invented
