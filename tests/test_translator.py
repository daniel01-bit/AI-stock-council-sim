"""Unit tests for in-place Thai translation of Researcher briefing, Agent votes/debate, and Meta-Judges."""

from __future__ import annotations

import json
from typing import TypeVar

import pytest
from pydantic import BaseModel

from src.preview import build_layout_preview_record
from src.translator import ThaiTranslationBatch, TranslatedEntry, translate_session_to_thai

TModel = TypeVar("TModel", bound=BaseModel)


class _MockTranslatorClient:
    model_name = "mock-translator"

    async def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: type[TModel],
        temperature: float = 0.2,
    ) -> TModel:
        assert response_schema is ThaiTranslationBatch
        json_part = user_prompt.split("\n\n", 1)[1]
        payload = json.loads(json_part)
        items = [TranslatedEntry(idx=entry["idx"], th=f"[TH] {entry['en']}") for entry in payload]
        return ThaiTranslationBatch(items=items)  # type: ignore[return-value]


@pytest.mark.asyncio
async def test_translate_session_to_thai_replaces_researcher_and_agent_texts_in_place() -> None:
    original = build_layout_preview_record(
        ticker="GOOGL",
        model_name="gemini-3.5-flash-lite",
        debate_rounds=1,
        judge_models=("gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite"),
    )
    orig_summary = original.fact_briefing.executive_summary
    orig_s1_reason = original.stage1_votes[0].reasoning

    translated = await translate_session_to_thai(original, _MockTranslatorClient())

    # Original record must remain untouched (EN toggle-back safety)
    assert original.fact_briefing.executive_summary == orig_summary
    assert original.stage1_votes[0].reasoning == orig_s1_reason

    # Researcher briefing translated in place
    assert translated.fact_briefing.executive_summary.startswith("[TH] ")
    assert all(f.startswith("[TH] ") for f in translated.fact_briefing.verified_facts)
    assert all(c.startswith("[TH] ") for c in translated.fact_briefing.key_catalysts)
    assert all(r.startswith("[TH] ") for r in translated.fact_briefing.key_risks)

    # All Agent votes & Debate turns translated in place
    assert all(v.reasoning.startswith("[TH] ") for v in translated.stage1_votes)
    assert all(v.reasoning.startswith("[TH] ") for v in translated.stage3_votes)
    assert all(t.message.startswith("[TH] ") for t in translated.debate_transcript)

    # Meta-Judge shadow decisions, final decision, and peer votes translated in place
    assert translated.meta_judge_panel is not None
    assert translated.meta_judge_panel.final_decision is not None
    assert translated.meta_judge_panel.final_decision.reasoning.startswith("[TH] ")
    assert all(sd.reasoning.startswith("[TH] ") for sd in translated.meta_judge_panel.shadow_decisions if sd.status == "OK")
    assert all(pv.reasoning.startswith("[TH] ") for pv in translated.meta_judge_panel.peer_votes if pv.status == "OK")
