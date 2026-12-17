"""Pure calculations on chronological adjusted daily closes."""
from statistics import mean


def ema(values, period):
    """Seed with a simple average, then return one EMA per remaining session."""
    result = [mean(values[:period])]
    for value in values[period:]:
        result.append(result[-1] + 2 / (period + 1) * (value - result[-1]))
    return result


def rsi(closes, period=14):
    changes = [b - a for a, b in zip(closes, closes[1:])]
    gain = mean(max(x, 0) for x in changes[:period])
    loss = mean(max(-x, 0) for x in changes[:period])
    for change in changes[period:]:
        gain = ((period - 1) * gain + max(change, 0)) / period
        loss = ((period - 1) * loss + max(-change, 0)) / period
    return 100 * gain / (gain + loss) if gain + loss else 50.0


def metrics(rows):
    closes = [p for _, p in rows]
    if len(closes) < 50:
        raise ValueError("Need at least 50 closes")
    slow = ema(closes, 26)
    fast = ema(closes, 12)[-len(slow):]
    macd = [a - b for a, b in zip(fast, slow)]
    signal = ema(macd, 9)[-1]
    return {"RSI_14": round(rsi(closes), 2),
            "MACD": round(macd[-1], 4),
            "MACD_signal": round(signal, 4),
            "MACD_histogram": round(macd[-1] - signal, 4),
            "session": rows[-1][0], "adjusted_close": closes[-1],
            "return_20_sessions_pct": round(100 * (closes[-1] / closes[-21] - 1), 2),
            **{f"SMA_{n}": round(mean(closes[-n:]), 4) for n in (20, 50)}}
