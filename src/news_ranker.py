"""Deterministic News Source Tiering, Recency Decay & Token Budget Allocator (v2.4).

Assigns every fetched article to Tier 1–4 based on publisher institutional reliability
and clickbait heuristics, applies exponential recency decay, drops Tier 4 noise before
it reaches any LLM, allocates character/token budgets proportionally by tier, and
computes an Evidence Quality Score (0–100) for the Strategy Gate.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from src.schemas import RawNewsItem

# Publisher keyword registries (case-insensitive substring match; checked T1 -> T2 -> T3)
TIER1_PUBLISHERS: tuple[str, ...] = (
    "sec filing",
    "sec 8-k",
    "sec 10-q",
    "sec 10-k",
    "reuters",
    "bloomberg",
    "wall street journal",
    "wsj",
    "financial times",
    "associated press",
    "dow jones",
    "pr newswire",
    "business wire",
    "globenewswire",
    "accesswire",
)

TIER2_PUBLISHERS: tuple[str, ...] = (
    "cnbc",
    "barron's",
    "barrons",
    "marketwatch",
    "investor's business daily",
    "investing.com",
    "techcrunch",
    "the information",
    "nikkei",
    "fortune",
    "forbes",
    "thestreet",
    "yahoo finance",  # Note: 'yahoo finance video' is caught explicitly as Tier 3 below!
)

TIER3_EXPLICIT_PUBLISHERS: tuple[str, ...] = (
    "yahoo finance video",
    "motley fool",
    "stocktwits",
    "seeking alpha",
    "zacks",
    "benzinga",
    "investorplace",
    "24/7 wall st",
    "tipranks",
    "insider monkey",
    "simply wall st",
    "barchart",
    "guru focus",
    "gurufocus",
)

# Deterministic Tier 4 clickbait / listicle / promo headline patterns (dropped pre-LLM)
_CLICKBAIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d+\s+(reasons?|stocks?|things?|ways?)\s+(you\s+)?(must|should|to)\s+(buy|sell|avoid|know)\b", re.IGNORECASE),
    re.compile(r"\bmake\s+you\s+a\s+millionaire\b", re.IGNORECASE),
    re.compile(r"\bcould\s+(explode|skyrocket|10x|soar\s+\d+%)\b", re.IGNORECASE),
    re.compile(r"\bshould\s+you\s+buy\b.*\bright\s+now\b", re.IGNORECASE),
    re.compile(r"\bprediction:\s*this\s+stock\b", re.IGNORECASE),
    re.compile(r"\bforget\s+[A-Z]{2,5}[,:]?\s+buy\b", re.IGNORECASE),
    re.compile(r"\bbetter\s+buy:", re.IGNORECASE),
    re.compile(r"\bif\s+you\s+invested\s+\$?\d+", re.IGNORECASE),
)

TIER_BASE_WEIGHT: dict[int, float] = {1: 1.00, 2: 0.70, 3: 0.30, 4: 0.00}
TIER_CHAR_BUDGET: dict[int, int] = {1: 650, 2: 320, 3: 120, 4: 0}
TIER_LABELS: dict[int, str] = {
    1: "T1 · Institutional",
    2: "T2 · Financial Press",
    3: "T3 · Retail/Opinion",
    4: "T4 · Clickbait",
}

DEFAULT_TOTAL_CHAR_BUDGET = 4500
MAX_TIER3_ITEMS = 3
RECENCY_HALFLIFE_HOURS = 72.0


@dataclass(frozen=True)
class RankedNewsBundle:
    """Output of deterministic source tiering & token-budget allocation."""

    items: list[RawNewsItem]
    evidence_quality_score: float
    tier_counts: dict[str, int]
    dropped_tier4_count: int


def is_clickbait_headline(title: str) -> bool:
    """Return True if a headline matches deterministic Tier 4 clickbait/listicle patterns."""
    cleaned = title.strip()
    if not cleaned:
        return True
    if "!!" in cleaned:
        return True
    return any(pat.search(cleaned) for pat in _CLICKBAIT_PATTERNS)


def classify_news_tier(title: str, publisher: str) -> int:
    """Assign deterministic reliability tier (1=highest, 4=clickbait noise)."""
    if is_clickbait_headline(title):
        return 4

    pub = publisher.strip().lower()
    if not pub or pub == "unknown":
        return 3

    # Check explicit Tier 3 first so 'Yahoo Finance Video' is never promoted to Tier 2 'Yahoo Finance'.
    for kw in TIER3_EXPLICIT_PUBLISHERS:
        if kw in pub:
            return 3
    for kw in TIER1_PUBLISHERS:
        if kw in pub:
            return 1
    for kw in TIER2_PUBLISHERS:
        if kw in pub:
            return 2
    return 3


def compute_recency_decay(published_at: str, as_of_dt: datetime) -> tuple[float, float | None]:
    """Compute exponential recency weight exp(-hours / 72.0) clamped to [0.10, 1.00]."""
    if not published_at:
        return 0.60, None
    raw = published_at.strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        hours_old = max(0.0, (as_of_dt - dt).total_seconds() / 3600.0)
        weight = max(0.10, min(1.0, math.exp(-hours_old / RECENCY_HALFLIFE_HOURS)))
        return round(weight, 3), round(hours_old, 1)
    except ValueError:
        return 0.60, None


def _truncate_clean(text: str, max_chars: int) -> str:
    cleaned = text.strip()
    if max_chars <= 0 or not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[: max(1, max_chars - 1)].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or cleaned[: max_chars - 1]) + "…"


def rank_and_budget_news(
    items: Sequence[RawNewsItem],
    *,
    as_of_utc: str | None = None,
    total_char_budget: int = DEFAULT_TOTAL_CHAR_BUDGET,
    max_tier3_items: int = MAX_TIER3_ITEMS,
) -> RankedNewsBundle:
    """Rank news by (source_tier * recency), drop Tier 4, allocate token budgets, and score evidence."""
    if as_of_utc:
        try:
            as_of_dt = datetime.fromisoformat(as_of_utc.replace("Z", "+00:00"))
            if as_of_dt.tzinfo is None:
                as_of_dt = as_of_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            as_of_dt = datetime.now(timezone.utc)
    else:
        as_of_dt = datetime.now(timezone.utc)

    scored: list[tuple[int, float, RawNewsItem]] = []
    dropped_t4 = 0

    for item in items:
        tier = classify_news_tier(item.title, item.publisher)
        if tier == 4:
            dropped_t4 += 1
            continue
        recency_w, _ = compute_recency_decay(item.published_at, as_of_dt)
        eff_weight = round(TIER_BASE_WEIGHT[tier] * recency_w, 3)
        enriched = item.model_copy(
            update={
                "source_tier": tier,
                "tier_label": TIER_LABELS[tier],
                "effective_weight": eff_weight,
            }
        )
        scored.append((tier, eff_weight, enriched))

    # Sort primarily by effective_weight descending, then tier ascending (T1 before T2 before T3)
    scored.sort(key=lambda tup: (-tup[1], tup[0]))

    selected: list[RawNewsItem] = []
    used_chars = 0
    t3_count = 0
    tier_counts: dict[str, int] = {"T1": 0, "T2": 0, "T3": 0}
    total_eff_weight = 0.0

    for tier, eff_weight, enriched in scored:
        if tier == 3 and t3_count >= max_tier3_items:
            continue

        remaining = total_char_budget - used_chars
        if remaining < 80:
            break

        per_item_budget = min(TIER_CHAR_BUDGET[tier], remaining)
        title_len = len(enriched.title)
        summary_budget = max(0, per_item_budget - title_len)
        budgeted_summary = _truncate_clean(enriched.summary, summary_budget) if summary_budget >= 25 else ""
        allocated = title_len + len(budgeted_summary)

        selected.append(
            enriched.model_copy(
                update={
                    "summary": budgeted_summary,
                    "allocated_chars": allocated,
                }
            )
        )
        used_chars += allocated
        total_eff_weight += eff_weight
        tier_counts[f"T{tier}"] += 1
        if tier == 3:
            t3_count += 1

    # Evidence Quality Score (0–100): saturates smoothly around ~4.0 cumulative effective weight
    # Example: 3 fresh T1 (~2.7) -> ~74/100; 3 T3 (~0.75) -> ~25/100 (fails >=35 gate -> NO TRADE).
    if total_eff_weight <= 0:
        quality_score = 0.0
    else:
        quality_score = round(100.0 * (1.0 - math.exp(-total_eff_weight / 2.2)), 1)

    return RankedNewsBundle(
        items=selected,
        evidence_quality_score=quality_score,
        tier_counts=tier_counts,
        dropped_tier4_count=dropped_t4,
    )
