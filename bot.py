import os
import time
import json
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pandas as pd
import numpy as np
import requests
from twelvedata import TDClient
from ta.volatility import AverageTrueRange
from ta.trend import EMAIndicator

# ================== KONFIGURACJA ==================
API_KEY = os.getenv("TWELVE_DATA_API_KEY")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

SYMBOL = "EUR/USD"
INTERVAL_H4 = "4h"
INTERVAL_DAILY = "1day"
OUTPUT_SIZE = 150

SWING_LOOKBACK = 5
MIN_BREAK_DISTANCE = 0.0008
RETEST_TOLERANCE = 0.0012
MIN_RR = 1.8
ATR_MULTIPLIER_SL = 0.4
CHECK_INTERVAL_SECONDS = 900  # co 15 minut
HEARTBEAT_HOURS = 6

STATE_FILE = Path("bot_state.json")
LOG_FILE = Path("signals_log.csv")

# ==================================================

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

td = TDClient(apikey=API_KEY)

def send_telegram(text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
    try:
        requests.post(url, json=payload, timeout=10)
    except Exception as e:
        logger.error(f"Błąd Telegram: {e}")

def load_state():
    if STATE_FILE.exists():
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {"active_levels": [], "last_heartbeat": None}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)

def get_candles(interval, outputsize=100):
    ts = td.time_series(symbol=SYMBOL, interval=interval, outputsize=outputsize, timezone="UTC")
    df = ts.as_pandas().sort_index()
    df = df.rename(columns=str.lower)
    return df

def find_swing_highs_lows(df, lookback=5):
    highs, lows = [], []
    for i in range(lookback, len(df) - lookback):
        if df["high"].iloc[i] == df["high"].iloc[i-lookback:i+lookback+1].max():
            highs.append((df.index[i], df["high"].iloc[i]))
        if df["low"].iloc[i] == df["low"].iloc[i-lookback:i+lookback+1].min():
            lows.append((df.index[i], df["low"].iloc[i]))
    return highs, lows

def get_daily_trend(df_daily):
    ema50 = EMAIndicator(close=df_daily["close"], window=50).ema_indicator()
    last_close = df_daily["close"].iloc[-1]
    last_ema = ema50.iloc[-1]
    if last_close > last_ema * 1.001:
        return "bullish"
    elif last_close < last_ema * 0.999:
        return "bearish"
    return "neutral"

def calculate_atr(df, period=14):
    atr = AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=period)
    return atr.average_true_range().iloc[-1]

def log_signal(signal):
    df_log = pd.DataFrame([signal])
    if LOG_FILE.exists():
        df_log.to_csv(LOG_FILE, mode="a", header=False, index=False)
    else:
        df_log.to_csv(LOG_FILE, index=False)

def should_send_heartbeat(state):
    if not state.get("last_heartbeat"):
        return True
    last = datetime.fromisoformat(state["last_heartbeat"])
    return datetime.now(timezone.utc) - last > timedelta(hours=HEARTBEAT_HOURS)

def analyze():
    logger.info("Analiza...")
    try:
        df_h4 = get_candles(INTERVAL_H4, OUTPUT_SIZE)
        df_daily = get_candles(INTERVAL_DAILY, 100)
    except Exception as e:
        logger.error(f"Błąd danych: {e}")
        send_telegram(f"⚠️ Błąd danych Twelve Data:\n<code>{e}</code>")
        return

    state = load_state()
    atr = calculate_atr(df_h4)
    trend = get_daily_trend(df_daily)
    current_price = df_h4["close"].iloc[-1]
    last_candle = df_h4.iloc[-1]
    prev_candle = df_h4.iloc[-2]

    # Heartbeat co 6 godzin
    if should_send_heartbeat(state):
        send_telegram(f"🟢 <b>Bot działa</b>\nOstatnia analiza: brak sygnału\nCena EURUSD: <code>{current_price:.5f}</code>\nTrend Daily: {trend.upper()}")
        state["last_heartbeat"] = datetime.now(timezone.utc).isoformat()
        save_state(state)

    highs, lows = find_swing_highs_lows(df_h4, SWING_LOOKBACK)
    recent_highs = [h for h in highs if h[0] > df_h4.index[-40]]
    recent_lows = [l for l in lows if l[0] > df_h4.index[-40]]

    for ts, level in recent_highs[-4:]:
        if last_candle["close"] > level + MIN_BREAK_DISTANCE and prev_candle["close"] <= level:
            level_id = f"res_{level:.5f}"
            if not any(l["id"] == level_id for l in state["active_levels"]):
                state["active_levels"].append({
                    "id": level_id, "level": level, "direction": "long", "status": "waiting_retest"
                })

    for ts, level in recent_lows[-4:]:
        if last_candle["close"] < level - MIN_BREAK_DISTANCE and prev_candle["close"] >= level:
            level_id = f"sup_{level:.5f}"
            if not any(l["id"] == level_id for l in state["active_levels"]):
                state["active_levels"].append({
                    "id": level_id, "level": level, "direction": "short", "status": "waiting_retest"
                })

    new_active = []
    for lvl in state["active_levels"]:
        if lvl["status"] != "waiting_retest":
            continue

        level = lvl["level"]
        direction = lvl["direction"]
        in_zone = abs(current_price - level) <= RETEST_TOLERANCE or (df_h4["low"].iloc[-1] <= level <= df_h4["high"].iloc[-1])

        if not in_zone:
            if direction == "long" and current_price > level + 0.008:
                continue
            if direction == "short" and current_price < level - 0.008:
                continue
            new_active.append(lvl)
            continue

        confirmed = False
        if direction == "long" and last_candle["close"] > level and last_candle["close"] > last_candle["open"]:
            confirmed = True
        if direction == "short" and last_candle["close"] < level and last_candle["close"] < last_candle["open"]:
            confirmed = True

        if confirmed:
            if direction == "long" and trend == "bearish":
                continue
            if direction == "short" and trend == "bullish":
                continue

            entry = current_price
            if direction == "long":
                sl = min(df_h4["low"].iloc[-3:].min(), level) - ATR_MULTIPLIER_SL * atr
                risk = entry - sl
                tp = entry + risk * MIN_RR
            else:
                sl = max(df_h4["high"].iloc[-3:].max(), level) + ATR_MULTIPLIER_SL * atr
                risk = sl - entry
                tp = entry - risk * MIN_RR

            rr = abs((tp - entry) / (entry - sl))
            if rr < MIN_RR:
                continue

            side = "LONG 🟢" if direction == "long" else "SHORT 🔴"
            msg = f"""
<b>SYGNAŁ SWING EURUSD</b>

{side}
Timeframe: H4
Trend Daily: {trend.upper()}

Wejście: <code>{entry:.5f}</code>
Stop Loss: <code>{sl:.5f}</code>
Take Profit: <code>{tp:.5f}</code>
Risk:Reward: 1:{rr:.1f}

Poziom: {level:.5f} (Break + Retest)
"""
            send_telegram(msg.strip())
            logger.info(f"Sygnał {side}")

            log_signal({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "side": direction,
                "entry": entry,
                "sl": sl,
                "tp": tp,
                "rr": round(rr, 2),
                "level": level,
                "trend": trend
            })
            lvl["status"] = "triggered"

        new_active.append(lvl)

    state["active_levels"] = [l for l in new_active if l.get("status") == "waiting_retest"]
    save_state(state)

def main():
    send_telegram("🤖 <b>EURUSD Swing Bot uruchomiony</b>\nStrategia: Break + Retest\nPotwierdzenie co 6 godzin")
    while True:
        try:
            analyze()
        except Exception as e:
            logger.exception("Błąd")
            send_telegram(f"💥 Błąd bota:\n<code>{str(e)[:500]}</code>")
        time.sleep(CHECK_INTERVAL_SECONDS)

if __name__ == "__main__":
    main()
