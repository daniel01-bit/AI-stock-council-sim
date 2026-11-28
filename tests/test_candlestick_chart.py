"""Unit tests for TradingView Lightweight Charts OHLCV formatter & HTML builder (1H / 4H / 1D)."""

from __future__ import annotations

import pandas as pd

from src.candlestick_chart import (
    build_tradingview_candlestick_html,
    format_ohlcv_for_tradingview,
)


def _sample_hourly_df() -> pd.DataFrame:
    idx = pd.date_range("2026-11-24 14:30", periods=14, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "Open": [100.0 + i * 0.5 for i in range(14)],
            "High": [101.2 + i * 0.5 for i in range(14)],
            "Low": [99.4 + i * 0.5 for i in range(14)],
            "Close": [100.6 + i * 0.5 for i in range(14)],
            "Volume": [10000 + i * 500 for i in range(14)],
        },
        index=idx,
    )


def test_format_ohlcv_for_tradingview_supports_1h_4h_and_1d() -> None:
    df = _sample_hourly_df()

    c_1h, v_1h = format_ohlcv_for_tradingview(df, timeframe="1H", entry_date="2026-11-24")
    assert len(c_1h) == 14
    assert len(v_1h) == 14
    assert isinstance(c_1h[0]["time"], int)

    c_4h, v_4h = format_ohlcv_for_tradingview(df, timeframe="4H", entry_date="2026-11-24")
    assert 1 <= len(c_4h) < len(c_1h)
    assert len(c_4h) == len(v_4h)
    assert all(bar["high"] >= max(bar["open"], bar["close"]) for bar in c_4h)
    assert all(bar["low"] <= min(bar["open"], bar["close"]) for bar in c_4h)

    daily_idx = pd.date_range("2026-11-24", periods=4, freq="1D")
    daily_df = pd.DataFrame(
        {
            "Open": [100.0, 102.0, 101.5, 104.0],
            "High": [103.0, 103.5, 104.5, 106.0],
            "Low": [99.5, 101.0, 100.5, 103.0],
            "Close": [102.0, 101.5, 104.0, 105.5],
            "Volume": [500000, 600000, 550000, 700000],
        },
        index=daily_idx,
    )
    c_1d, _ = format_ohlcv_for_tradingview(daily_df, timeframe="1D", entry_date="2026-11-25")
    assert len(c_1d) == 3
    assert c_1d[0]["time"] == "2026-11-25"
    assert c_1d[-1]["time"] == "2026-11-27"


def test_build_tradingview_candlestick_html_renders_both_themes_and_entry_line() -> None:
    df = _sample_hourly_df()
    c_1h, v_1h = format_ohlcv_for_tradingview(df, timeframe="1H", entry_date="2026-11-24")

    html_dark = build_tradingview_candlestick_html(
        ticker="NVDA",
        timeframe="1H",
        candles=c_1h,
        volumes=v_1h,
        entry_price=100.50,
        entry_date="2026-11-24",
        dark_mode=True,
    )
    assert "lightweight-charts" in html_dark
    assert "#181A1F" in html_dark
    assert "#D4AF6A" in html_dark
    assert "Entry $100.50" in html_dark

    html_light = build_tradingview_candlestick_html(
        ticker="NVDA",
        timeframe="1H",
        candles=c_1h,
        volumes=v_1h,
        entry_price=100.50,
        entry_date="2026-11-24",
        dark_mode=False,
    )
    assert "#F5F3EE" in html_light
    assert "#1E3252" in html_light
