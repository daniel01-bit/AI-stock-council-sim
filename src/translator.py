"""On-demand Thai translation for Researcher FactBriefing, Agent opinions, Debate turns, and Meta-Judges."""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from src.llm_client import StructuredLLMClient
from src.schemas import SessionRecord

_TRANSLATOR_SYSTEM_PROMPT = """\
You are a senior Thai financial editor translating an English stock council briefing into natural, \
concise, institutional Thai.

STRICT RULES:
1. Translate EVERY item accurately into fluent, natural Thai suitable for a financial research desk \
(not stiff literal translation).
2. PRESERVE exact stock tickers (e.g. NVDA, GOOGL, AAPL, SPY), company names, dollar prices ($265.29), \
percentages (+3.65%), dates, and standard action tags (BUY, HOLD, SELL) unchanged.
3. Return one entry per input `idx` with the exact same `idx` integer. Do not skip or merge items.
"""


class TranslatedEntry(BaseModel):
    """Single indexed Thai translation entry."""

    idx: int = Field(ge=0)
    th: str = Field(min_length=1)


class ThaiTranslationBatch(BaseModel):
    """Batch structured output mapping input indices to Thai translations."""

    items: list[TranslatedEntry] = Field(default_factory=list)


def collect_translatable_texts(record: SessionRecord) -> list[str]:
    """Extract a deduplicated ordered list of all human-readable prose strings in a SessionRecord."""
    seen: set[str] = set()
    texts: list[str] = []

    def _add(val: str | None) -> None:
        if not val:
            return
        cleaned = val.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            texts.append(cleaned)

    # 1. Researcher Fact Briefing
    fb = record.fact_briefing
    _add(fb.executive_summary)
    for item in fb.verified_facts:
        _add(item)
    for item in fb.key_catalysts:
        _add(item)
    for item in fb.key_risks:
        _add(item)
    _add(fb.data_warning)

    # 2. Stage 1 & Stage 3 Agent Votes
    for v in record.stage1_votes:
        _add(v.reasoning)
    for v in record.stage3_votes:
        _add(v.reasoning)

    # 3. Stage 2 Debate Transcript
    for t in record.debate_transcript:
        _add(t.message)

    # 4. Counterfactual Lab (Full-Herd debate transcript, if present)
    for br in record.counterfactual_branches:
        for t in br.debate_transcript:
            _add(t.message)

    # 5. Meta-Judge Panel (Shadow Decisions, Final Decision, Peer Votes, Tie-breaker)
    mp = record.meta_judge_panel
    if mp is not None:
        for sd in mp.shadow_decisions:
            if sd.status == "OK":
                _add(sd.reasoning)
        if mp.final_decision and mp.final_decision.status == "OK":
            _add(mp.final_decision.reasoning)
        for pv in mp.peer_votes:
            if pv.status == "OK":
                _add(pv.reasoning)
        _add(mp.tie_breaker_reason)

    return texts


def apply_translation_map(record: SessionRecord, translations: dict[str, str]) -> SessionRecord:
    """Return a deep copy of `record` with all matched English prose replaced in place by Thai."""
    cloned = record.model_copy(deep=True)

    def _sub(val: str | None) -> str | None:
        if val is None:
            return None
        key = val.strip()
        return translations.get(key, val)

    def _sub_req(val: str) -> str:
        return translations.get(val.strip(), val)

    fb = cloned.fact_briefing
    fb.executive_summary = _sub_req(fb.executive_summary)
    fb.verified_facts = [_sub_req(item) for item in fb.verified_facts]
    fb.key_catalysts = [_sub_req(item) for item in fb.key_catalysts]
    fb.key_risks = [_sub_req(item) for item in fb.key_risks]
    fb.data_warning = _sub(fb.data_warning)

    for v in cloned.stage1_votes:
        v.reasoning = _sub_req(v.reasoning)
    for v in cloned.stage3_votes:
        v.reasoning = _sub_req(v.reasoning)
    for t in cloned.debate_transcript:
        t.message = _sub_req(t.message)
    for br in cloned.counterfactual_branches:
        for t in br.debate_transcript:
            t.message = _sub_req(t.message)

    mp = cloned.meta_judge_panel
    if mp is not None:
        for sd in mp.shadow_decisions:
            if sd.status == "OK":
                sd.reasoning = _sub_req(sd.reasoning)
        if mp.final_decision and mp.final_decision.status == "OK":
            mp.final_decision.reasoning = _sub_req(mp.final_decision.reasoning)
        for pv in mp.peer_votes:
            if pv.status == "OK":
                pv.reasoning = _sub_req(pv.reasoning)
        mp.tie_breaker_reason = _sub(mp.tie_breaker_reason)

    return cloned


async def translate_session_to_thai(
    record: SessionRecord,
    llm_client: StructuredLLMClient,
) -> SessionRecord:
    """Translate Researcher briefing, Agent votes/debate, and Meta-Judges to Thai in one batch call."""
    texts = collect_translatable_texts(record)
    if not texts:
        return record.model_copy(deep=True)

    payload = [{"idx": i, "en": txt} for i, txt in enumerate(texts)]
    user_prompt = (
        "Translate all English entries below into natural Thai financial prose, "
        "preserving each `idx` exactly:\n\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )

    batch = await llm_client.generate_structured(
        system_prompt=_TRANSLATOR_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_schema=ThaiTranslationBatch,
        temperature=0.2,
    )

    trans_map: dict[str, str] = {}
    for entry in batch.items:
        if 0 <= entry.idx < len(texts):
            translated = entry.th.strip()
            if translated:
                trans_map[texts[entry.idx]] = translated

    return apply_translation_map(record, trans_map)
