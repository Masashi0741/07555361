import os
import json
import csv
import time
import traceback
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ===== ★設定 =====
SYMBOL = "EURUSD=X"
PAIR_LABEL = "EUR/USD"
COOLDOWN_MIN = 30              # ★テスト用（確認後に30へ戻す）
THRESHOLD = 0.6               # ★テスト用（確認後に0.55へ戻す）
HORIZON_BARS = 12             # 5分足×12本 = 1時間後を予想
STALE_MIN = 30                # 最新足がこれより古ければ休場とみなす(分)
# =================

WEBHOOK = os.environ.get("DISCORD_WEBHOOK_URL", "")
BASE = os.path.dirname(os.path.abspath(__file__))
STATE_PATH = os.path.join(BASE, "state.json")
LOG_PATH = os.path.join(BASE, "predictions.csv")
JST = timezone(timedelta(hours=9))

COLOR_UP = 0x2ECC71
COLOR_DOWN = 0xE74C3C
COLOR_INFO = 0x3498DB
COLOR_WARN = 0xF39C12


def send_embed(title, color, fields=None, description=None, footer=None):
    print(title, flush=True)
    if not WEBHOOK:
        print("★ WEBHOOK未設定: Secretの名前と値を確認してください", flush=True)  # ★追加
        return
    embed = {
        "title": title,
        "color": color,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if description:
        embed["description"] = description
    if fields:
        embed["fields"] = fields
    if footer:
        embed["footer"] = {"text": footer}
    try:
        r = requests.post(WEBHOOK, json={"embeds": [embed]}, timeout=10)  # ★変更
        print(f"★ Discord送信結果: {r.status_code} {r.text[:200]}", flush=True)  # ★追加
    except Exception as e:
        print(f"Discord送信エラー: {e}", flush=True)


def fetch():
    df = yf.download(SYMBOL, period="59d", interval="5m",
                     progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def build_features(df):
    c = df["Close"]
    f = pd.DataFrame(index=df.index)
    for n in (1, 3, 6, 12, 24):
        f[f"ret{n}"] = c.pct_change(n)
    delta = c.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    dn = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi"] = (100 - 100 / (1 + up / dn)).replace([np.inf, -np.inf], np.nan)
    f["ma_dist"] = c / c.rolling(48).mean() - 1
    f["vol"] = c.pct_change().rolling(12).std()
    hour = df.index.hour + df.index.minute / 60
    f["h_sin"] = np.sin(2 * np.pi * hour / 24)
    f["h_cos"] = np.cos(2 * np.pi * hour / 24)
    return f


def train(df):
    f = build_features(df)
    c = df["Close"]
    future = c.shift(-HORIZON_BARS)
    valid = future.notna()
    data = f[valid].dropna()
    y = (future[data.index] > c[data.index]).astype(int)
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=1000))
    model.fit(data, y)
    return model


def load_state():
    state = {"last_notify": 0, "pending": [], "results": [],
             "report_date": None, "errors": 0}
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, encoding="utf-8") as fp:
            state.update(json.load(fp))
    return state


def save_state(state):
    with open(STATE_PATH, "w", encoding="utf-8") as fp:
        json.dump(state, fp, ensure_ascii=False, indent=1)


def log_prediction(now, price, direction, prob):
    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        if new:
            w.writerow(["time_jst", "price", "direction", "prob"])
        w.writerow([datetime.fromtimestamp(now, JST).isoformat(timespec="seconds"),
                    price, direction, round(prob, 4)])


def resolve_pending(state, df, now):
    remaining = []
    for p in state["pending"]:
        due = p["ts"] + HORIZON_BARS * 5 * 60
        if now < due:
            remaining.append(p)
            continue
        due_ts = pd.Timestamp(datetime.fromtimestamp(due, timezone.utc))  # ★変更
        past = df.loc[df.index <= due_ts, "Close"]  # ★追加
        price = past.iloc[-1] if len(past) else np.nan  # ★変更
        if pd.isna(price):
            remaining.append(p)
            continue
        win = int((price > p["price"]) == (p["dir"] == "UP"))
        day = datetime.fromtimestamp(now, JST).strftime("%Y-%m-%d")
        state["results"].append([day, win])
    state["pending"] = remaining


def daily_report(state, now):
    today = datetime.fromtimestamp(now, JST).strftime("%Y-%m-%d")
    if state["report_date"] is None:
        state["report_date"] = today
        return
    if today == state["report_date"]:
        return
    d = state["report_date"]
    rs = [w for dt, w in state["results"] if dt == d]
    if rs:
        wins = sum(rs)
        send_embed(f"📊 日次レポート  {d}", COLOR_INFO, fields=[
            {"name": "勝ち", "value": f"{wins}", "inline": True},
            {"name": "負け", "value": f"{len(rs) - wins}", "inline": True},
            {"name": "勝率", "value": f"{wins / len(rs):.0%}", "inline": True},
        ])
    else:
        send_embed(f"📊 日次レポート  {d}", COLOR_INFO,
                   description="判定済みの予想はありませんでした")
    state["report_date"] = today
    state["results"] = [r for r in state["results"] if r[0] == today]


def run(state):
    now = time.time()
    df = fetch()
    if df.empty:
        raise RuntimeError("データが空です")

    resolve_pending(state, df, now)
    daily_report(state, now)

    age_min = (pd.Timestamp.now(tz="UTC") - df.index[-1]).total_seconds() / 60
    if age_min > STALE_MIN:
        print(f"休場中(最新足が{age_min:.0f}分前)", flush=True)
        return

    model = train(df)
    x = build_features(df).iloc[[-1]]
    if x.isna().any(axis=None):
        return
    p_up = float(model.predict_proba(x)[0, 1])
    direction = "UP" if p_up >= 0.5 else "DOWN"
    prob = max(p_up, 1 - p_up)  # 高いほうの確率
    price = float(df["Close"].iloc[-1])
    print(f"p_up={p_up:.3f} prob={prob:.3f}", flush=True)

    cooled = now - state["last_notify"] >= COOLDOWN_MIN * 60
    if prob >= THRESHOLD and cooled:
        if direction == "UP":
            title, color = f"📈 上昇予想（{prob:.1%}）", COLOR_UP
        else:
            title, color = f"📉 下落予想（{prob:.1%}）", COLOR_DOWN
        send_embed(title, color, fields=[
            {"name": "通貨ペア", "value": PAIR_LABEL, "inline": True},
            {"name": "現在値", "value": f"`{price:.5f}`", "inline": True},
            {"name": "予想対象", "value": "1時間後", "inline": True},
        ])
        state["pending"].append({"ts": now, "price": price, "dir": direction})
        state["last_notify"] = now
        log_prediction(now, price, direction, prob)


def main():
    state = load_state()
    before = json.dumps(state, sort_keys=True)
    try:
        run(state)
        state["errors"] = 0
    except Exception as e:
        state["errors"] += 1
        print(f"エラー({state['errors']}回目): {e}", flush=True)
        traceback.print_exc()  # ★追加
        if state["errors"] == 3:
            send_embed("⚠️ 3回連続でエラー", COLOR_WARN, description=str(e)[:500])
    if json.dumps(state, sort_keys=True) != before:
        save_state(state)


if __name__ == "__main__":
    main()
