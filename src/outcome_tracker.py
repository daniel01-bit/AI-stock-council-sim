"""Per-Session Live Outcome Tracker (Run Date -> Latest Viewed Date).

Strictly fetches closing prices only (no new news, no technical indicators, no disk writes)
to compute realized % price change, simulated directional profit, MFE/MAE, excess vs SPY,
and live Hit/Miss attribution for Council, Meta-Judges, and all 5 Personas.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from src.evaluator import fetch_daily_closes_since
from src.schemas import SessionRecord
from src.strategy import evaluate_record_strategy

CloseSeriesFetcher = Callable[[str, str], pd.Series]


@dataclass(frozen=True)
class OutcomeAttributionRow:
    """Live Hit/Miss & simulated directional PnL for one decision maker."""

    actor: str
    role: str
    vote: str
    simulated_pnl_pct: float
    status: str  # "HIT" | "MISS" | "HOLD" | "FLAT"


@dataclass(frozen=True)
class LiveOutcomeSnapshot:
    """Ephemeral in-memory outcome snapshot computed from Run Date to Latest Close."""

    ticker: str
    entry_date: str
    entry_price: float
    latest_date: str
    latest_price: float
    checked_at_utc: str
    trading_days_elapsed: int
    price_change_pct: float
    spy_change_pct: float | None
    excess_vs_spy_pct: float | None
    max_gain_pct: float
    max_drawdown_pct: float
    council_pnl_pct: float
    meta_pnl_pct: float | None
    strategy_action: str
    strategy_alloc_pct: float
    strategy_pnl_pct: float
    price_path: list[tuple[str, float, float]] = field(default_factory=list)
    attribution_rows: list[OutcomeAttributionRow] = field(default_factory=list)


def _score_vote(vote: str | None, price_change_pct: float) -> tuple[float, str]:
    """Return (simulated_directional_pnl_pct, status) for a BUY/SELL/HOLD/LONG/SHORT call."""
    if vote in ("BUY", "LONG"):
        pnl = round(price_change_pct, 2)
        if price_change_pct > 0:
            return pnl, "HIT"
        if price_change_pct < 0:
            return pnl, "MISS"
        return 0.0, "FLAT"
    if vote in ("SELL", "SHORT"):
        pnl = round(-price_change_pct, 2)
        if price_change_pct < 0:
            return pnl, "HIT"
        if price_change_pct > 0:
            return pnl, "MISS"
        return 0.0, "FLAT"
    return 0.0, "HOLD"


def compute_live_outcome(
    record: SessionRecord,
    *,
    close_fetcher: CloseSeriesFetcher = fetch_daily_closes_since,
) -> LiveOutcomeSnapshot:
    """Compare a saved SessionRecord's entry price against the latest market close."""
    entry_date = record.fact_briefing.price_end_date
    entry_price = float(record.fact_briefing.price_end)
    entry_ts = pd.Timestamp(entry_date[:10]).normalize()
    checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    stock_closes = close_fetcher(record.ticker, entry_date)
    spy_closes = close_fetcher("SPY", entry_date)

    # Include entry date anchor + all strictly newer trading sessions
    post_closes = stock_closes.loc[stock_closes.index > entry_ts] if len(stock_closes) > 0 else pd.Series(dtype=float)

    price_path: list[tuple[str, float, float]] = [(entry_date[:10], round(entry_price, 2), 0.0)]
    if len(post_closes) > 0 and entry_price > 0:
        for ts, px in post_closes.items():
            px_f = float(px)
            pct_from_entry = round(((px_f - entry_price) / entry_price) * 100.0, 2)
            price_path.append((ts.strftime("%Y-%m-%d"), round(px_f, 2), pct_from_entry))

        latest_ts = post_closes.index[-1]
        latest_date = latest_ts.strftime("%Y-%m-%d")
        latest_price = round(float(post_closes.iloc[-1]), 2)
        trading_days = len(post_closes)
        pct_moves = [item[2] for item in price_path]
        price_change_pct = pct_moves[-1]
        max_gain_pct = max(pct_moves)
        max_drawdown_pct = min(pct_moves)
    else:
        latest_ts = entry_ts
        latest_date = entry_date[:10]
        latest_price = round(entry_price, 2)
        trading_days = 0
        price_change_pct = 0.0
        max_gain_pct = 0.0
        max_drawdown_pct = 0.0

    # SPY benchmark over the exact same date window
    spy_change_pct: float | None = None
    excess_vs_spy_pct: float | None = None
    if trading_days > 0 and len(spy_closes) > 0:
        spy_entry_rows = spy_closes.loc[spy_closes.index <= entry_ts]
        spy_latest_rows = spy_closes.loc[spy_closes.index <= latest_ts]
        if len(spy_entry_rows) > 0 and len(spy_latest_rows) > 0:
            spy_start = float(spy_entry_rows.iloc[-1])
            spy_end = float(spy_latest_rows.iloc[-1])
            if spy_start > 0:
                spy_change_pct = round(((spy_end - spy_start) / spy_start) * 100.0, 2)
                excess_vs_spy_pct = round(price_change_pct - spy_change_pct, 2)

    # Simulated directional PnL for Council, Meta-Judge, Strategy Ticket, and all 5 Personas
    council_pnl, council_status = _score_vote(record.final_verdict, price_change_pct)

    meta_verdict: str | None = None
    meta_pnl: float | None = None
    meta_status: str | None = None
    if record.meta_judge_panel and record.meta_judge_panel.final_decision:
        meta_verdict = record.meta_judge_panel.final_decision.verdict
        meta_pnl, meta_status = _score_vote(meta_verdict, price_change_pct)

    ticket = record.strategy_ticket or evaluate_record_strategy(record)
    raw_strat_pnl, strat_status = _score_vote(ticket.action, price_change_pct)
    strategy_pnl_pct = round(raw_strat_pnl * (ticket.alloc_pct / 100.0), 2) if ticket.action != "NO TRADE" else 0.0

    attribution: list[OutcomeAttributionRow] = [
        OutcomeAttributionRow(
            actor="Council (Fog-of-War)",
            role="Final Verdict",
            vote=record.final_verdict,
            simulated_pnl_pct=council_pnl,
            status=council_status,
        )
    ]
    if meta_verdict is not None and meta_pnl is not None and meta_status is not None:
        attribution.append(
            OutcomeAttributionRow(
                actor=f"Meta-Judge ({record.meta_judge_panel.selected_final_judge_id or 'Winner'})",
                role=record.meta_judge_panel.selected_final_model_name or "Final Judge",
                vote=meta_verdict,
                simulated_pnl_pct=meta_pnl,
                status=meta_status,
            )
        )
    attribution.append(
        OutcomeAttributionRow(
            actor=f"Strategy Ticket ({ticket.alloc_pct:.0f}%)",
            role="Standalone T+5D",
            vote=ticket.action,
            simulated_pnl_pct=strategy_pnl_pct,
            status=strat_status,
        )
    )
    for vote in record.stage3_votes:
        vpnl, vstatus = _score_vote(vote.vote, price_change_pct)
        attribution.append(
            OutcomeAttributionRow(
                actor=vote.agent_name,
                role="Council Persona",
                vote=vote.vote,
                simulated_pnl_pct=vpnl,
                status=vstatus,
            )
        )

    return LiveOutcomeSnapshot(
        ticker=record.ticker,
        entry_date=entry_date[:10],
        entry_price=round(entry_price, 2),
        latest_date=latest_date,
        latest_price=latest_price,
        checked_at_utc=checked_at,
        trading_days_elapsed=trading_days,
        price_change_pct=price_change_pct,
        spy_change_pct=spy_change_pct,
        excess_vs_spy_pct=excess_vs_spy_pct,
        max_gain_pct=max_gain_pct,
        max_drawdown_pct=max_drawdown_pct,
        council_pnl_pct=council_pnl,
        meta_pnl_pct=meta_pnl,
        strategy_action=ticket.action,
        strategy_alloc_pct=ticket.alloc_pct,
        strategy_pnl_pct=strategy_pnl_pct,
        price_path=price_path,
        attribution_rows=attribution,
    )
