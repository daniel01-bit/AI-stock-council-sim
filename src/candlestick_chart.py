"""TradingView Lightweight Charts candlestick builder (1H / 4H / 1D) from Entry Date to Latest.

Strictly OHLCV price candles + Entry Price line ONLY (zero technical indicators).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Literal

import pandas as pd
import yfinance as yf

TimeframeChoice = Literal["1H", "4H", "1D"]


def _normalize_ohlcv_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    cols = df.columns
    if isinstance(cols, pd.MultiIndex):
        df = df.copy()
        df.columns = cols.get_level_values(0)
    required = ["Open", "High", "Low", "Close"]
    if not all(c in df.columns for c in required):
        return pd.DataFrame()
    clean = df.copy()
    if "Volume" not in clean.columns:
        clean["Volume"] = 0.0
    clean = clean[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=required)
    return clean.sort_index()


def format_ohlcv_for_tradingview(
    df: pd.DataFrame,
    *,
    timeframe: TimeframeChoice,
    entry_date: str,
) -> tuple[list[dict], list[dict]]:
    """Convert an OHLCV DataFrame into TradingView Lightweight Charts (candles, volumes) lists."""
    clean = _normalize_ohlcv_frame(df)
    if clean.empty:
        return [], []

    entry_day = pd.Timestamp(entry_date[:10]).normalize()
    idx = pd.to_datetime(clean.index)
    if getattr(idx, "tz", None) is not None:
        idx_naive_date = idx.tz_convert("UTC").tz_localize(None).normalize()
    else:
        idx_naive_date = idx.normalize()
    clean = clean.loc[idx_naive_date >= entry_day]
    if clean.empty:
        return [], []

    if timeframe == "4H":
        clean = (
            clean.resample("4h", origin="start_day")
            .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
            .dropna(subset=["Open", "High", "Low", "Close"])
        )

    candles: list[dict] = []
    volumes: list[dict] = []
    seen_times: set[int | str] = set()

    for ts, row in clean.iterrows():
        o = round(float(row["Open"]), 2)
        h = round(float(row["High"]), 2)
        l = round(float(row["Low"]), 2)
        c = round(float(row["Close"]), 2)
        v = float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0

        if timeframe == "1D":
            t_val: int | str = pd.Timestamp(ts).strftime("%Y-%m-%d")
        else:
            ts_obj = pd.Timestamp(ts)
            if ts_obj.tzinfo is None:
                ts_obj = ts_obj.tz_localize("UTC")
            else:
                ts_obj = ts_obj.tz_convert("UTC")
            t_val = int(ts_obj.timestamp())

        if t_val in seen_times:
            continue
        seen_times.add(t_val)

        is_up = c >= o
        candles.append({"time": t_val, "open": o, "high": h, "low": l, "close": c})
        volumes.append(
            {
                "time": t_val,
                "value": round(v, 2),
                "color": "rgba(34, 197, 94, 0.28)" if is_up else "rgba(239, 68, 68, 0.28)",
            }
        )

    return candles, volumes


def fetch_ohlcv_since(
    ticker: str,
    entry_date: str,
    timeframe: TimeframeChoice = "1H",
) -> tuple[list[dict], list[dict], TimeframeChoice, str | None]:
    """Fetch OHLCV candles from `entry_date` up to now for 1H, 4H, or 1D timeframe."""
    sym = ticker.strip().upper()
    entry_dt = datetime.strptime(entry_date[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
    now_utc = datetime.now(timezone.utc)
    days_ago = max(0, (now_utc - entry_dt).days)

    effective_tf: TimeframeChoice = timeframe
    note: str | None = None
    if timeframe in ("1H", "4H") and days_ago > 700:
        effective_tf = "1D"
        note = "Intraday 1H/4H data is limited to 700 days; showing 1D candles."

    # Pad 1 calendar day back before filtering >= entry_date to avoid timezone boundary clips
    fetch_start = (entry_dt - timedelta(days=1)).strftime("%Y-%m-%d")
    yf_interval = "1d" if effective_tf == "1D" else "60m"

    tk = yf.Ticker(sym)
    hist = tk.history(start=fetch_start, interval=yf_interval, auto_adjust=True)
    candles, volumes = format_ohlcv_for_tradingview(
        hist, timeframe=effective_tf, entry_date=entry_date
    )

    # Graceful fallback to 1D if intraday feed returned empty (e.g. weekend or index symbol)
    if not candles and effective_tf != "1D":
        hist_daily = tk.history(start=fetch_start, interval="1d", auto_adjust=True)
        candles, volumes = format_ohlcv_for_tradingview(
            hist_daily, timeframe="1D", entry_date=entry_date
        )
        if candles:
            effective_tf = "1D"
            note = "Intraday candles unavailable for this window; showing 1D candles."

    return candles, volumes, effective_tf, note


def build_tradingview_candlestick_html(
    *,
    ticker: str,
    timeframe: TimeframeChoice,
    candles: list[dict],
    volumes: list[dict],
    entry_price: float,
    entry_date: str,
    dark_mode: bool = False,
    height: int = 410,
) -> str:
    """Build self-contained HTML rendering a TradingView Lightweight Charts candlestick widget."""
    if dark_mode:
        bg = "#181A1F"
        card_border = "#2C303A"
        text_color = "#E7E4DC"
        muted_color = "#9A9FA8"
        grid_color = "rgba(44, 48, 58, 0.72)"
        up_color = "#22C55E"
        down_color = "#EF4444"
        entry_line_color = "#D4AF6A"
        crosshair_color = "rgba(212, 175, 106, 0.55)"
    else:
        bg = "#F5F3EE"
        card_border = "#D5CFC4"
        text_color = "#1C222D"
        muted_color = "#5C6370"
        grid_color = "rgba(213, 207, 196, 0.65)"
        up_color = "#146C43"
        down_color = "#9B1C1C"
        entry_line_color = "#1E3252"
        crosshair_color = "rgba(30, 50, 82, 0.45)"

    candles_json = json.dumps(candles)
    volumes_json = json.dumps(volumes)
    is_intraday = "true" if timeframe != "1D" else "false"
    first_time_json = json.dumps(candles[0]["time"]) if candles else "null"
    safe_ticker = json.dumps(ticker.upper())
    safe_tf = json.dumps(timeframe)
    safe_entry_date = json.dumps(entry_date[:10])
    chart_h = max(260, height - 48)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    overflow: hidden;
  }}
  .tv-shell {{
    background: {bg};
    border: 1px solid {card_border};
    border-radius: 8px;
    padding: 10px 12px 8px 12px;
    box-sizing: border-box;
  }}
  .tv-legend {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 6px;
    font-size: 12px;
    color: {text_color};
  }}
  .tv-title {{
    font-weight: 700;
    letter-spacing: 0.03em;
  }}
  .tv-ohlc {{
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    font-variant-numeric: tabular-nums;
    color: {muted_color};
  }}
  .tv-ohlc strong {{
    color: {text_color};
    font-weight: 600;
  }}
  .tv-badge {{
    color: {entry_line_color};
    font-weight: 600;
  }}
  #tv-chart {{
    width: 100%;
    height: {chart_h}px;
  }}
  .tv-fallback {{
    color: {muted_color};
    font-size: 13px;
    padding: 24px;
    text-align: center;
  }}
</style>
</head>
<body>
<div class="tv-shell">
  <div class="tv-legend">
    <div>
      <span class="tv-title">{ticker.upper()} &middot; {timeframe}</span>
      &nbsp;<span class="tv-badge">Entry ${entry_price:,.2f} ({entry_date[:10]})</span>
    </div>
    <div id="tv-ohlc" class="tv-ohlc"></div>
  </div>
  <div id="tv-chart"></div>
</div>

<script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
<script>
(function() {{
  const container = document.getElementById('tv-chart');
  const ohlcEl = document.getElementById('tv-ohlc');
  const candles = {candles_json};
  const volumes = {volumes_json};
  const entryPrice = {entry_price:.4f};
  const firstTime = {first_time_json};
  const isIntraday = {is_intraday};

  if (typeof LightweightCharts === 'undefined') {{
    container.innerHTML = '<div class="tv-fallback">TradingView chart library could not be loaded (check internet access).</div>';
    return;
  }}

  const chart = LightweightCharts.createChart(container, {{
    width: container.clientWidth,
    height: {chart_h},
    layout: {{
      background: {{ type: 'solid', color: '{bg}' }},
      textColor: '{text_color}',
      fontFamily: "'IBM Plex Mono', monospace",
      fontSize: 11,
    }},
    grid: {{
      vertLines: {{ color: '{grid_color}' }},
      horzLines: {{ color: '{grid_color}' }},
    }},
    crosshair: {{
      mode: LightweightCharts.CrosshairMode.Normal,
      vertLine: {{ color: '{crosshair_color}', width: 1, style: 2 }},
      horzLine: {{ color: '{crosshair_color}', width: 1, style: 2 }},
    }},
    rightPriceScale: {{
      borderColor: '{card_border}',
      scaleMargins: {{ top: 0.1, bottom: 0.24 }},
    }},
    timeScale: {{
      borderColor: '{card_border}',
      timeVisible: isIntraday,
      secondsVisible: false,
      rightOffset: 3,
      barSpacing: isIntraday ? 10 : 18,
    }},
  }});

  const candleSeries = chart.addCandlestickSeries({{
    upColor: '{up_color}',
    downColor: '{down_color}',
    borderUpColor: '{up_color}',
    borderDownColor: '{down_color}',
    wickUpColor: '{up_color}',
    wickDownColor: '{down_color}',
  }});
  candleSeries.setData(candles);

  // Dashed horizontal Entry Price line
  candleSeries.createPriceLine({{
    price: entryPrice,
    color: '{entry_line_color}',
    lineWidth: 2,
    lineStyle: LightweightCharts.LineStyle.Dashed,
    axisLabelVisible: true,
    title: 'ENTRY',
  }});

  if (firstTime !== null) {{
    candleSeries.setMarkers([{{
      time: firstTime,
      position: 'belowBar',
      color: '{entry_line_color}',
      shape: 'arrowUp',
      text: 'BUY / RUN',
    }}]);
  }}

  const volSeries = chart.addHistogramSeries({{
    priceFormat: {{ type: 'volume' }},
    priceScaleId: '',
  }});
  volSeries.priceScale().applyOptions({{
    scaleMargins: {{ top: 0.80, bottom: 0.0 }},
  }});
  volSeries.setData(volumes);

  function renderLegend(bar) {{
    if (!bar) return;
    const chg = entryPrice > 0 ? ((bar.close - entryPrice) / entryPrice) * 100 : 0;
    const sign = chg >= 0 ? '+' : '';
    const chgColor = chg >= 0 ? '{up_color}' : '{down_color}';
    ohlcEl.innerHTML =
      '<span>O <strong>' + bar.open.toFixed(2) + '</strong></span>' +
      '<span>H <strong>' + bar.high.toFixed(2) + '</strong></span>' +
      '<span>L <strong>' + bar.low.toFixed(2) + '</strong></span>' +
      '<span>C <strong>' + bar.close.toFixed(2) + '</strong></span>' +
      '<span style="color:' + chgColor + ';font-weight:700;">' + sign + chg.toFixed(2) + '%</span>';
  }}

  if (candles.length > 0) {{
    renderLegend(candles[candles.length - 1]);
  }}

  chart.subscribeCrosshairMove((param) => {{
    if (!param || !param.time) {{
      if (candles.length > 0) renderLegend(candles[candles.length - 1]);
      return;
    }}
    const bar = param.seriesData.get(candleSeries);
    if (bar) renderLegend(bar);
  }});

  chart.timeScale().fitContent();

  window.addEventListener('resize', () => {{
    chart.applyOptions({{ width: container.clientWidth }});
  }});
}})();
</script>
</body>
</html>
"""
