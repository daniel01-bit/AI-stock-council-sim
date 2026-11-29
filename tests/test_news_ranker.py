"""Unit tests for v2.4 News Source Tiering, Recency Decay, Token Budget, Gate 5, and Dual-Mode UI."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.news_ranker import (
    MAX_TIER3_ITEMS,
    classify_news_tier,
    compute_recency_decay,
    is_clickbait_headline,
    rank_and_budget_news,
)
from src.prompts import build_researcher_prompt, format_fact_briefing
from src.schemas import (
    AgentVote,
    BehavioralMetrics,
    FactBriefing,
    MarketContext,
    RawNewsItem,
)
from src.strategy import build_strategy_ticket


def test_classify_news_tier_and_clickbait() -> None:
    assert classify_news_tier("NVIDIA files Q3 10-Q with record datacenter revenue", "SEC Filing") == 1
    assert classify_news_tier("Reuters: Cloud capex beats street estimates", "Reuters") == 1
    assert classify_news_tier("Bloomberg: Export licensing update", "Bloomberg") == 1

    assert classify_news_tier("Chipmakers rally on hyperscaler demand", "CNBC") == 2
    assert classify_news_tier("Semiconductor supply chain eases", "MarketWatch") == 2
    assert classify_news_tier("NVIDIA Q3 earnings preview", "Yahoo Finance") == 2

    # Explicit Tier 3 must NOT be promoted to Tier 2 'Yahoo Finance'
    assert classify_news_tier("Why AI stocks moved today", "Yahoo Finance Video") == 3
    assert classify_news_tier("Is NVDA still a buy?", "The Motley Fool") == 3
    assert classify_news_tier("Retail traders discuss NVDA", "Stocktwits") == 3
    assert classify_news_tier("Some random blog post", "Unknown") == 3

    # Tier 4 clickbait / listicle dropped regardless of publisher
    assert is_clickbait_headline("10 Reasons You Must Buy Chip Stocks Right Now!!") is True
    assert classify_news_tier("10 Reasons You Must Buy Chip Stocks Right Now", "Reuters") == 4
    assert classify_news_tier("This AI Stock Could Explode 10x in 2027", "CNBC") == 4
    assert classify_news_tier("Better Buy: NVDA vs AMD", "The Motley Fool") == 4


def test_recency_decay_favors_fresher_news() -> None:
    as_of = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
    w_2h, h_2h = compute_recency_decay("2026-11-29T10:00:00Z", as_of)
    w_72h, h_72h = compute_recency_decay("2026-11-26T12:00:00Z", as_of)
    w_120h, h_120h = compute_recency_decay("2026-11-24T12:00:00Z", as_of)
    w_ancient, _ = compute_recency_decay("2025-01-01T00:00:00Z", as_of)

    assert h_2h == 2.0 and h_72h == 72.0 and h_120h == 120.0
    assert w_2h > w_72h > w_120h >= 0.10
    assert w_ancient == 0.10  # floor clamp


def test_rank_and_budget_news_tiering_caps_and_char_budget() -> None:
    long_summary = "Detailed institutional commentary on supply chain capacity, margins, and enterprise orders. " * 12
    items = [
        RawNewsItem(
            title="10 Reasons You Must Buy NVDA Right Now!!",
            publisher="Clickbait Finance",
            published_at="2026-11-29T11:30:00Z",
            summary=long_summary,
        ),
        RawNewsItem(
            title="NVIDIA reports Q3 datacenter backlog expansion",
            publisher="Reuters",
            published_at="2026-11-29T10:00:00Z",
            summary=long_summary,
        ),
        RawNewsItem(
            title="NVIDIA older supply chain report",
            publisher="Reuters",
            published_at="2026-11-24T10:00:00Z",
            summary=long_summary,
        ),
        RawNewsItem(
            title="Hyperscalers raise 2027 AI capex guidance",
            publisher="CNBC",
            published_at="2026-11-29T09:00:00Z",
            summary=long_summary,
        ),
        # 5 Tier-3 items -> should be capped at MAX_TIER3_ITEMS (3)
        *[
            RawNewsItem(
                title=f"Retail commentary #{i} on NVDA valuation",
                publisher="The Motley Fool",
                published_at="2026-11-29T08:00:00Z",
                summary=long_summary,
            )
            for i in range(5)
        ],
    ]

    bundle = rank_and_budget_news(items, as_of_utc="2026-11-29T12:00:00Z", total_char_budget=2500)

    assert bundle.dropped_tier4_count == 1
    assert bundle.tier_counts["T1"] == 2
    assert bundle.tier_counts["T2"] == 1
    assert bundle.tier_counts["T3"] == MAX_TIER3_ITEMS
    assert sum(x.allocated_chars for x in bundle.items) <= 2500

    # Fresh Reuters T1 must rank first, ahead of CNBC T2 and older Reuters T1
    assert bundle.items[0].publisher == "Reuters"
    assert "backlog" in bundle.items[0].title
    assert bundle.items[0].source_tier == 1

    # Token/char budget allocation: T1 > T2 > T3
    t1_chars = bundle.items[0].allocated_chars
    t2_chars = next(x.allocated_chars for x in bundle.items if x.source_tier == 2)
    t3_chars = next(x.allocated_chars for x in bundle.items if x.source_tier == 3)
    assert t1_chars > t2_chars > t3_chars

    # Evidence quality score should be solid (> 50) with 2 T1 + 1 T2 + 3 T3
    assert bundle.evidence_quality_score > 50.0


def test_t3_only_bundle_produces_low_evidence_quality_score() -> None:
    items = [
        RawNewsItem(
            title=f"Opinion piece #{i}",
            publisher="The Motley Fool",
            published_at="2026-11-28T12:00:00Z",
            summary="Retail commentary.",
        )
        for i in range(4)
    ]
    bundle = rank_and_budget_news(items, as_of_utc="2026-11-29T12:00:00Z")
    assert bundle.tier_counts == {"T1": 0, "T2": 0, "T3": 3}
    assert bundle.evidence_quality_score < 35.0


def _sample_votes() -> list[AgentVote]:
    return [
        AgentVote(
            agent_id="fundamentalist",
            agent_name="The Fundamentalist",
            vote="BUY",
            confidence=8,
            prob_up_5d=72,
            position_pct=55,
            reasoning="Strong datacenter backlog.",
        ),
        AgentVote(
            agent_id="macro_analyst",
            agent_name="The Macro Analyst",
            vote="BUY",
            confidence=8,
            prob_up_5d=70,
            position_pct=50,
            reasoning="Hyperscaler capex expanding.",
        ),
        AgentVote(
            agent_id="contrarian",
            agent_name="The Contrarian",
            vote="BUY",
            confidence=7,
            prob_up_5d=65,
            position_pct=40,
            reasoning="Valuation still reasonable vs growth.",
        ),
        AgentVote(
            agent_id="retail_fomo",
            agent_name="The Retail FOMO",
            vote="BUY",
            confidence=9,
            prob_up_5d=75,
            position_pct=70,
            reasoning="Momentum strong.",
        ),
        AgentVote(
            agent_id="paranoid_bear",
            agent_name="The Paranoid Bear",
            vote="HOLD",
            confidence=6,
            prob_up_5d=50,
            position_pct=0,
            reasoning="Export risks remain.",
        ),
    ]


def _make_briefing(*, evidence_quality_score: float, tier_counts: dict[str, int]) -> FactBriefing:
    return FactBriefing(
        ticker="NVDA",
        company_name="NVIDIA",
        as_of_utc="2026-11-29T12:00:00Z",
        price_start_7d=150.0,
        price_start_date="2026-11-22",
        price_end=158.0,
        price_end_date="2026-11-29",
        price_change_7d_pct=5.33,
        executive_summary="Enterprise AI demand remains elevated.",
        verified_facts=["[T1] Backlog expanded.", "[T1] Cloud capex raised.", "[T2] Supply chain stable."],
        key_catalysts=["Hyperscaler orders"],
        key_risks=["Export controls."],
        evidence_quality_score=evidence_quality_score,
        tier_counts=tier_counts,
    )


def test_strategy_gate5_evidence_quality(tmp_path) -> None:
    votes = _sample_votes()
    bm = BehavioralMetrics(
        herding_rate=0.0,
        opinion_shift_rate=0.0,
        confidence_polarization=0.2,
        stage1_entropy=0.72,
        stage3_entropy=0.72,
        mean_prob_up_5d_stage1=66.4,
        mean_prob_up_5d_stage3=66.4,
        mean_position_pct_stage1=43.0,
        mean_position_pct_stage3=43.0,
    )
    missing_calibrator = tmp_path / "no_calibrator.json"

    # Low evidence score AND 0 T1 -> Gate 5 blocks trade
    ticket_blocked = build_strategy_ticket(
        briefing=_make_briefing(evidence_quality_score=24.0, tier_counts={"T1": 0, "T2": 0, "T3": 3}),
        stage3_votes=votes,
        final_verdict="BUY",
        behavioral_metrics=bm,
        meta_judge_panel=None,
        calibrator_path=missing_calibrator,
    )
    assert ticket_blocked.evidence_gate_passed is False
    assert ticket_blocked.action == "NO TRADE"
    assert ticket_blocked.alloc_pct == 0.0

    # Score < 35 BUT at least 1 T1 source -> Gate 5 passes
    ticket_t1 = build_strategy_ticket(
        briefing=_make_briefing(evidence_quality_score=30.0, tier_counts={"T1": 1, "T2": 0, "T3": 0}),
        stage3_votes=votes,
        final_verdict="BUY",
        behavioral_metrics=bm,
        meta_judge_panel=None,
        calibrator_path=missing_calibrator,
    )
    assert ticket_t1.evidence_gate_passed is True
    assert ticket_t1.action == "LONG"

    # Score >= 35 with T2 sources -> Gate 5 passes
    ticket_t2 = build_strategy_ticket(
        briefing=_make_briefing(evidence_quality_score=58.0, tier_counts={"T1": 0, "T2": 3, "T3": 1}),
        stage3_votes=votes,
        final_verdict="BUY",
        behavioral_metrics=bm,
        meta_judge_panel=None,
        calibrator_path=missing_calibrator,
    )
    assert ticket_t2.evidence_gate_passed is True
    assert ticket_t2.action == "LONG"


def test_prompt_helpers_include_tier_tags_and_evidence_score() -> None:
    ctx = MarketContext(
        ticker="NVDA",
        company_name="NVIDIA",
        fetched_at_utc="2026-11-29T12:00:00Z",
        price_start_7d=150.0,
        price_start_date="2026-11-22",
        price_end=158.0,
        price_end_date="2026-11-29",
        price_change_7d_pct=5.33,
        evidence_quality_score=72.5,
        tier_counts={"T1": 2, "T2": 1, "T3": 0},
        dropped_tier4_count=1,
        news_items=[
            RawNewsItem(
                title="Reuters: Backlog rises",
                publisher="Reuters",
                published_at="2026-11-29T10:00:00Z",
                summary="Orders strong.",
                source_tier=1,
                tier_label="T1 · Institutional",
                effective_weight=0.97,
                allocated_chars=36,
            )
        ],
    )
    researcher_prompt = build_researcher_prompt(ctx)
    assert "[TIER 1 · T1 · Institutional · Weight 0.97]" in researcher_prompt
    assert "Evidence Quality Score: 72/100" in researcher_prompt

    briefing = _make_briefing(evidence_quality_score=72.5, tier_counts={"T1": 2, "T2": 1, "T3": 0})
    formatted = format_fact_briefing(briefing)
    assert "Evidence Quality Score: 72/100" in formatted
    assert "T1 Institutional: 2" in formatted
    assert "T2 Financial Press: 1" in formatted


def test_app_dual_mode_en_and_th_no_raw_i18n_keys() -> None:
    raw_key_re = re.compile(r"\b(sec_|trk_|mode_|refresh_price_btn|run_mode_label)\w*\b")

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Verify Dual-Mode radio exists in sidebar and switching works cleanly
    assert len(at.sidebar.radio) >= 1
    assert len(at.sidebar.radio[0].options) == 2
    at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[1]).run()
    assert not at.exception

    # Toggle Thai mode
    thai_toggles = [t for t in at.sidebar.toggle if "ไทย" in (t.label or "")]
    assert len(thai_toggles) == 1
    thai_toggles[0].set_value(True).run()
    assert not at.exception

    # Ensure no raw i18n keys leaked into rendered markdown/metrics/buttons
    rendered_texts: list[str] = []
    for m in at.markdown:
        rendered_texts.append(m.value or "")
    for met in at.metric:
        rendered_texts.append(met.label or "")
        rendered_texts.append(str(met.value or ""))
    for btn in at.button:
        rendered_texts.append(btn.label or "")
    joined = "\n".join(rendered_texts)
    assert raw_key_re.search(joined) is None, f"Raw i18n key leaked: {raw_key_re.findall(joined)}"
