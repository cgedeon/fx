# fx_scalp_bot_v2.py
# DEMO-FIRST FX bot: 1:2 RR, min confidence 95, risk controls included
# pip install requests pandas numpy

import os, time, requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta

OANDA_API_KEY = os.getenv("OANDA_API_KEY")
OANDA_ACCOUNT_ID = os.getenv("OANDA_ACCOUNT_ID")

BASE_URL = "https://api-fxpractice.oanda.com/v3"  # DEMO ONLY
HEADERS = {"Authorization": f"Bearer {OANDA_API_KEY}", "Content-Type": "application/json"}

PAIR = "USD_CAD"
GRANULARITY = "M5"

MIN_CONFIDENCE = 95
RISK_PIPS = 5
REWARD_PIPS = 10  # 1:2 RR
RISK_PER_TRADE_PCT = 0.25
MAX_TRADES_PER_DAY = 5
MAX_DAILY_LOSS_PCT = 1.0
MAX_SPREAD_PIPS = 1.5

PIP_SIZE = 0.0001
SLEEP_SECONDS = 60


# ---------------- API HELPERS ----------------

def request(method, endpoint, **kwargs):
    url = f"{BASE_URL}{endpoint}"
    r = requests.request(method, url, headers=HEADERS, timeout=15, **kwargs)
    r.raise_for_status()
    return r.json()


def get_candles(count=300):
    data = request(
        "GET",
        f"/instruments/{PAIR}/candles",
        params={"count": count, "granularity": GRANULARITY, "price": "M"}
    )

    rows = []
    for c in data["candles"]:
        if c["complete"]:
            rows.append({
                "time": c["time"],
                "open": float(c["mid"]["o"]),
                "high": float(c["mid"]["h"]),
                "low": float(c["mid"]["l"]),
                "close": float(c["mid"]["c"])
            })

    return pd.DataFrame(rows)


def get_bid_ask():
    data = request(
        "GET",
        f"/accounts/{OANDA_ACCOUNT_ID}/pricing",
        params={"instruments": PAIR}
    )

    price = data["prices"][0]
    bid = float(price["bids"][0]["price"])
    ask = float(price["asks"][0]["price"])
    spread_pips = (ask - bid) / PIP_SIZE

    return bid, ask, spread_pips


def get_account():
    data = request("GET", f"/accounts/{OANDA_ACCOUNT_ID}/summary")
    account = data["account"]

    return {
        "balance": float(account["balance"]),
        "nav": float(account["NAV"]),
        "pl": float(account["pl"]),
        "open_trade_count": int(account["openTradeCount"])
    }


def get_open_positions():
    data = request("GET", f"/accounts/{OANDA_ACCOUNT_ID}/openPositions")
    return data.get("positions", [])


def has_open_position():
    positions = get_open_positions()

    for p in positions:
        if p["instrument"] == PAIR:
            long_units = int(float(p["long"]["units"]))
            short_units = int(float(p["short"]["units"]))
            if long_units != 0 or short_units != 0:
                return True

    return False


# ---------------- RISK / NEWS FILTERS ----------------

def is_news_blackout():
    """
    Manual high-impact news blackout.
    Add important CAD/USD events here in UTC.
    Example format:
    ("2026-05-15 12:30", "US CPI")
    """

    blackout_events_utc = [
        # ("2026-05-15 12:30", "US CPI"),
        # ("2026-05-16 12:30", "Canada CPI"),
        # ("2026-05-17 18:00", "FOMC"),
    ]

    now = datetime.now(timezone.utc)

    for event_time_str, event_name in blackout_events_utc:
        event_time = datetime.strptime(event_time_str, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)

        if event_time - timedelta(minutes=30) <= now <= event_time + timedelta(minutes=30):
            return True, event_name

    return False, None


def calculate_units(balance, entry, stop):
    risk_amount = balance * (RISK_PER_TRADE_PCT / 100)
    risk_distance = abs(entry - stop)

    # USD/CAD approximation when account currency is USD:
    # pip value per unit ≈ pip size / price
    pip_value_per_unit = PIP_SIZE / entry
    risk_pips = risk_distance / PIP_SIZE
    dollar_risk_per_unit = risk_pips * pip_value_per_unit

    if dollar_risk_per_unit <= 0:
        return 0

    units = risk_amount / dollar_risk_per_unit
    return int(units)


# ---------------- INDICATORS / SIGNAL ----------------

def calculate_indicators(df):
    df["ema_20"] = df["close"].ewm(span=20).mean()
    df["ema_50"] = df["close"].ewm(span=50).mean()

    tr1 = df["high"] - df["low"]
    tr2 = abs(df["high"] - df["close"].shift())
    tr3 = abs(df["low"] - df["close"].shift())
    df["tr"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["atr"] = df["tr"].rolling(14).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    df["asian_high"] = df["high"].rolling(36).max()
    df["asian_low"] = df["low"].rolling(36).min()

    return df.dropna()


def get_signal(df):
    last = df.iloc[-1]
    prev = df.iloc[-2]

    long_score = 0
    short_score = 0
    reasons = []

    # Trend
    if last["ema_20"] > last["ema_50"]:
        long_score += 25
        reasons.append("EMA bullish")
    elif last["ema_20"] < last["ema_50"]:
        short_score += 25
        reasons.append("EMA bearish")

    # Momentum
    if last["close"] > prev["close"]:
        long_score += 15
    elif last["close"] < prev["close"]:
        short_score += 15

    # RSI
    if 50 < last["rsi"] < 70:
        long_score += 20
        reasons.append("RSI long zone")
    elif 30 < last["rsi"] < 50:
        short_score += 20
        reasons.append("RSI short zone")

    # Breakout confirmation
    recent_high = df.iloc[-6:-1]["high"].max()
    recent_low = df.iloc[-6:-1]["low"].min()

    if last["close"] > recent_high:
        long_score += 25
        reasons.append("Breakout long")
    elif last["close"] < recent_low:
        short_score += 25
        reasons.append("Breakdown short")

    # Volatility
    atr_pips = last["atr"] / PIP_SIZE
    if atr_pips >= 4:
        long_score += 10
        short_score += 10
        reasons.append("ATR active")
    else:
        return None, 0, "ATR too low"

    # Conflict protection
    if abs(long_score - short_score) < 20:
        return None, max(long_score, short_score), "Mixed signal"

    if long_score >= MIN_CONFIDENCE and long_score > short_score:
        return "long", long_score, ", ".join(reasons)

    if short_score >= MIN_CONFIDENCE and short_score > long_score:
        return "short", short_score, ", ".join(reasons)

    return None, max(long_score, short_score), "Below confidence threshold"


# ---------------- EXECUTION ----------------

def place_trade(direction):
    bid, ask, spread = get_bid_ask()
    account = get_account()

    if spread > MAX_SPREAD_PIPS:
        print(f"Blocked: spread too high: {spread:.2f} pips")
        return None

    if has_open_position():
        print("Blocked: already have open position.")
        return None

    if direction == "long":
        entry = ask
        stop_loss = entry - RISK_PIPS * PIP_SIZE
        take_profit = entry + REWARD_PIPS * PIP_SIZE
        units = calculate_units(account["balance"], entry, stop_loss)

    else:
        entry = bid
        stop_loss = entry + RISK_PIPS * PIP_SIZE
        take_profit = entry - REWARD_PIPS * PIP_SIZE
        units = -calculate_units(account["balance"], entry, stop_loss)

    if units == 0:
        print("Blocked: units calculated as zero.")
        return None

    order = {
        "order": {
            "instrument": PAIR,
            "units": str(units),
            "type": "MARKET",
            "positionFill": "DEFAULT",
            "stopLossOnFill": {"price": f"{stop_loss:.5f}"},
            "takeProfitOnFill": {"price": f"{take_profit:.5f}"}
        }
    }

    result = request("POST", f"/accounts/{OANDA_ACCOUNT_ID}/orders", json=order)

    print("TRADE PLACED")
    print("Direction:", direction)
    print("Entry:", entry)
    print("SL:", stop_loss)
    print("TP:", take_profit)
    print("Units:", units)

    return result


# ---------------- BACKTEST ----------------

def simple_backtest():
    df = calculate_indicators(get_candles(1000))

    wins = 0
    losses = 0
    trades = 0

    for i in range(100, len(df) - 5):
        sample = df.iloc[:i].copy()
        direction, confidence, reason = get_signal(sample)

        if not direction or confidence < MIN_CONFIDENCE:
            continue

        entry = df.iloc[i]["close"]

        if direction == "long":
            sl = entry - RISK_PIPS * PIP_SIZE
            tp = entry + REWARD_PIPS * PIP_SIZE

            future = df.iloc[i + 1:i + 6]

            hit_tp = (future["high"] >= tp).any()
            hit_sl = (future["low"] <= sl).any()

        else:
            sl = entry + RISK_PIPS * PIP_SIZE
            tp = entry - REWARD_PIPS * PIP_SIZE

            future = df.iloc[i + 1:i + 6]

            hit_tp = (future["low"] <= tp).any()
            hit_sl = (future["high"] >= sl).any()

        if hit_tp and not hit_sl:
            wins += 1
            trades += 1
        elif hit_sl and not hit_tp:
            losses += 1
            trades += 1
        elif hit_tp and hit_sl:
            losses += 1
            trades += 1

    win_rate = wins / trades * 100 if trades else 0
    expectancy = ((wins * REWARD_PIPS) - (losses * RISK_PIPS)) / trades if trades else 0

    print("BACKTEST RESULT")
    print("Trades:", trades)
    print("Wins:", wins)
    print("Losses:", losses)
    print("Win rate:", round(win_rate, 2), "%")
    print("Expectancy:", round(expectancy, 2), "pips/trade")


# ---------------- MAIN LOOP ----------------

def bot_loop():
    trades_today = 0
    start_nav = get_account()["nav"]
    current_day = datetime.now(timezone.utc).date()

    while True:
        try:
            now = datetime.now(timezone.utc)

            if now.date() != current_day:
                current_day = now.date()
                trades_today = 0
                start_nav = get_account()["nav"]

            account = get_account()
            daily_loss_pct = ((start_nav - account["nav"]) / start_nav) * 100

            if daily_loss_pct >= MAX_DAILY_LOSS_PCT:
                print(f"Daily loss limit hit: {daily_loss_pct:.2f}%")
                time.sleep(300)
                continue

            if trades_today >= MAX_TRADES_PER_DAY:
                print("Max trades reached today.")
                time.sleep(300)
                continue

            blackout, event = is_news_blackout()
            if blackout:
                print(f"News blackout active: {event}")
                time.sleep(300)
                continue

            bid, ask, spread = get_bid_ask()
            if spread > MAX_SPREAD_PIPS:
                print(f"Spread too high: {spread:.2f} pips")
                time.sleep(SLEEP_SECONDS)
                continue

            df = calculate_indicators(get_candles())
            direction, confidence, reason = get_signal(df)

            print(f"{now} | {PAIR} | Direction: {direction} | Confidence: {confidence} | Spread: {spread:.2f} | {reason}")

            if direction and confidence >= MIN_CONFIDENCE:
                result = place_trade(direction)
                if result:
                    trades_today += 1

            time.sleep(SLEEP_SECONDS)

        except Exception as e:
            print("ERROR:", e)
            time.sleep(SLEEP_SECONDS)


if __name__ == "__main__":
    # First run backtest:
    simple_backtest("your_1_minute_data.csv")

    # Then run live demo:
    # bot_loop()
    