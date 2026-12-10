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
COOLDOWN_MIN = 30
THRESHOLD = 0.60              # ★変更: 各手法の確率がこれ以上なら「有効」
MIN_AGREE = 2                 # ★追加: 同じ方向で有効な手法がこの数以上なら通知
HORIZON_MIN = 60              # ★追加: 何分後を予想するか
HORIZON_BARS = 12             # 5分足×12本 = 1時間後
HORIZON_BARS_1M = 60          # ★追加: 1分足×60本 = 1時間後
SWING_K = 6                   # ★追加: 高値・安値の判定に使う左右の本数
STALE_MIN = 30                # 最新足がこれより古ければ休場とみなす(分)
# =================

WEBHOOK = os.environ.get("DISCORD_WEBHOOK_URL", "")
BASE = os.path.dirname(os.path.abspath(__file__))
STATE_PATH = os.path.join(BASE, "state.json")
LOG_PATH = os.path.join(BASE, "predictions_v2.csv")   # ★変更(列が変わるため新ファイル)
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


def fetch(period="59d", interval="5m"):          # ★変更
    df = yf.download(SYMBOL, period=period, interval=interval,   # ★変更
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


def train(df, horizon):                           # ★変更
    f = build_features(df)
    c = df["Close"]
    future = c.shift(-horizon)                    # ★変更
    valid = future.notna()
    data = f[valid].dropna()
    y = (future[data.index] > c[data.index]).astype(int)
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=1000))
    model.fit(data, y)
    return model

# ===== ★追加ここから: 4手法の予想 =====
def ml_predict(df, horizon):
    model = train(df, horizon)
    x = build_features(df).iloc[[-1]]
    if x.isna().any(axis=None):
        return None
    p_up = float(model.predict_proba(x)[0, 1])
    return ("UP" if p_up >= 0.5 else "DOWN"), max(p_up, 1 - p_up)


def swing_points(df, k=SWING_K):
    """左右k本より高い(低い)足を高値(安値)として、確定した時点の行に置く"""
    w = 2 * k + 1
    h, l = df["High"], df["Low"]
    hi = h.where(h == h.rolling(w, center=True).max()).shift(k)
    lo = l.where(l == l.rolling(w, center=True).min()).shift(k)
    return hi, lo


def fib_signal(df):
    """直近スイングの38.2〜61.8%戻し圏なら、元のトレンド継続方向(1=UP, -1=DOWN)"""
    hi, lo = swing_points(df)
    c = df["Close"]
    pos = pd.Series(np.arange(len(df)), index=df.index)
    hi_last, lo_last = hi.ffill(), lo.ffill()
    hi_pos = pos.where(hi.notna()).ffill()
    lo_pos = pos.where(lo.notna()).ffill()
    rng = hi_last - lo_last
    up_leg = hi_pos > lo_pos                      # 直近が高値 = 上昇後の押し
    r = np.where(up_leg, (hi_last - c) / rng, (c - lo_last) / rng)
    ok = (rng > 0) & (r >= 0.382) & (r <= 0.618)
    sig = np.where(ok, np.where(up_leg, 1, -1), 0)
    return pd.Series(sig, index=df.index)


def _elliott_rule(p):
    """p: [(1=高値/-1=安値, 価格), ...] 高値と安値が交互。1=UP, -1=DOWN, 0=なし"""
    def vals(n):
        q = p[-n:]
        s = -q[0][0]                              # 安値始まり=+1 / 高値始まり=-1
        return s, [s * x[1] for x in q]

    if len(p) >= 6:                               # 5波完了 → 反転
        s, v = vals(6)
        shape = (v[1] > v[0] and v[1] > v[2] and v[3] > v[2]
                 and v[3] > v[4] and v[5] > v[4])
        w1, w3, w5 = v[1] - v[0], v[3] - v[2], v[5] - v[4]
        if (shape and v[2] > v[0] and v[4] > v[1] and v[3] > v[1]
                and w3 >= min(w1, w5)):
            return -s
    if len(p) >= 5:                               # 第4波終了 → 第5波へ
        s, v = vals(5)
        shape = v[1] > v[0] and v[1] > v[2] and v[3] > v[2] and v[3] > v[4]
        if (shape and v[2] > v[0] and v[4] > v[1] and v[3] > v[1]
                and (v[3] - v[2]) >= (v[1] - v[0])):
            return s
    if len(p) >= 3:                               # 第2波終了 → 第3波へ
        s, v = vals(3)
        if v[1] > v[0] and v[1] > v[2] and v[2] > v[0]:
            retr = (v[1] - v[2]) / (v[1] - v[0])
            if 0.382 <= retr <= 0.786:
                return s
    return 0


def elliott_signal(df, ttl=24):
    """簡易エリオット。パターンが見つかってからttl本(5分足=2時間)だけ有効"""
    hi, lo = swing_points(df)
    sig = np.zeros(len(df))
    piv, cur, last = [], 0, -10**9
    for i in range(len(df)):
        new = [(1, hi.iat[i])] if not np.isnan(hi.iat[i]) else []
        if not np.isnan(lo.iat[i]):
            new.append((-1, lo.iat[i]))
        for t, pr in new:
            if piv and piv[-1][0] == t:           # 同種が続いたらより極端な方に更新
                if (t == 1 and pr > piv[-1][1]) or (t == -1 and pr < piv[-1][1]):
                    piv[-1] = (t, pr)
            else:
                piv.append((t, pr))
        if new:
            piv = piv[-8:]
            cur, last = _elliott_rule(piv), i
        sig[i] = cur if i - last <= ttl else 0
    return pd.Series(sig, index=df.index)


def hit_rates(sig, df, horizon):
    """過去に同じ方向のサインが出たとき、実際に当たった割合"""
    c = df["Close"]
    fut = c.shift(-horizon)
    valid = fut.notna()
    rates = {}
    for s, name in ((1, "UP"), (-1, "DOWN")):
        m = valid & (sig == s)
        if m.sum() >= 30:
            win = (fut[m] > c[m]) if s == 1 else (fut[m] < c[m])
            rates[name] = float(win.mean())
    return rates


def rule_predict(sig, df, horizon):
    s = int(sig.iloc[-1])
    if s == 0:
        return None
    d = "UP" if s == 1 else "DOWN"
    rate = hit_rates(sig, df, horizon).get(d)
    return None if rate is None else (d, rate)


def collect_predictions(df5):
    jobs = {
        "5分足": lambda: ml_predict(df5, HORIZON_BARS),
        "1分足": lambda: ml_predict(fetch("7d", "1m"), HORIZON_BARS_1M),
        "フィボナッチ": lambda: rule_predict(fib_signal(df5), df5, HORIZON_BARS),
        "エリオット": lambda: rule_predict(elliott_signal(df5), df5, HORIZON_BARS),
    }
    preds = {}
    for name, job in jobs.items():
        try:
            preds[name] = job()
        except Exception as e:                    # 1手法が失敗しても他は続行
            print(f"{name}: エラー {e}", flush=True)
            preds[name] = None
    return preds
# ===== ★追加ここまで =====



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


def log_prediction(now, price, preds):            # ★変更
    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        if new:
            w.writerow(["time_jst", "price", "method", "direction", "prob"])   # ★変更
        t = datetime.fromtimestamp(now, JST).isoformat(timespec="seconds")
        for name, r in preds.items():             # ★追加
            if r:
                w.writerow([t, price, name, r[0], round(r[1], 4)])


def resolve_pending(state, df, now):
    remaining = []
    for p in state["pending"]:
        due = p["ts"] + HORIZON_MIN * 60          # ★変更
        if now < due:
            remaining.append(p)
            continue
        due_ts = pd.Timestamp(datetime.fromtimestamp(due, timezone.utc))  # ★変更
        past = df.loc[df.index <= due_ts, "Close"]  # ★追加
        price = past.iloc[-1] if len(past) else np.nan  # ★変更
        if pd.isna(price):
            remaining.append(p)
            continue
        day = datetime.fromtimestamp(now, JST).strftime("%Y-%m-%d")
        preds = {"総合": p["dir"], **p.get("preds", {})}      # ★追加
        for name, d in preds.items():                          # ★追加
            win = int((price > p["price"]) == (d == "UP"))     # ★変更
            state["results"].append([day, win, name])          # ★変更
    state["pending"] = remaining


def daily_report(state, now):
    today = datetime.fromtimestamp(now, JST).strftime("%Y-%m-%d")
    if state["report_date"] is None:
        state["report_date"] = today
        return
    if today == state["report_date"]:
        return
    d = state["report_date"]
    stats = {}                                                   # ★変更ここから
    for r in state["results"]:
        if r[0] != d:
            continue
        name = r[2] if len(r) > 2 else "総合"                    # 旧形式の記録にも対応
        w, t = stats.get(name, (0, 0))
        stats[name] = (w + r[1], t + 1)
    if stats:
        fields = [{"name": n, "value": f"{w}勝 {t - w}敗（{w / t:.0%}）", "inline": True}
                  for n, (w, t) in sorted(stats.items(), key=lambda kv: kv[0] != "総合")]
        send_embed(f"📊 日次レポート  {d}", COLOR_INFO, fields=fields)   # ★変更ここまで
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

    price = float(df["Close"].iloc[-1])
    preds = collect_predictions(df)
    for name, r in preds.items():
        print(f"{name}: {r}", flush=True)

    valid = {n: r for n, r in preds.items() if r and r[1] >= THRESHOLD}
    n_up = sum(1 for d, _ in valid.values() if d == "UP")
    n_down = len(valid) - n_up
    if n_up >= MIN_AGREE and n_up > n_down:
        direction = "UP"
    elif n_down >= MIN_AGREE and n_down > n_up:
        direction = "DOWN"
    else:
        return
    if now - state["last_notify"] < COOLDOWN_MIN * 60:
        return

    agree = {n: r for n, r in valid.items() if r[0] == direction}
    best = max(r[1] for r in agree.values())      # 一致した手法の中で一番高い確率
    if direction == "UP":
        title, color = f"📈 上昇予想（{best:.1%}）", COLOR_UP
    else:
        title, color = f"📉 下落予想（{best:.1%}）", COLOR_DOWN

    lines = []
    for name, r in preds.items():
        if r is None:
            lines.append(f"▫️ {name}　ー（判定なし）")
        else:
            icon = "📈" if r[0] == "UP" else "📉"
            mark = "✅" if name in agree else "▫️"
            lines.append(f"{mark} {name}　{icon} {r[0]}（{r[1]:.1%}）")

    send_embed(title, color, fields=[
        {"name": "通貨ペア", "value": PAIR_LABEL, "inline": True},
        {"name": "現在値", "value": f"`{price:.5f}`", "inline": True},
        {"name": "予想対象", "value": "1時間後", "inline": True},
        {"name": "手法別", "value": "\n".join(lines), "inline": False},
    ])
    state["pending"].append({"ts": now, "price": price, "dir": direction,
                             "preds": {n: r[0] for n, r in preds.items() if r}})
    state["last_notify"] = now
    log_prediction(now, price, {"総合": (direction, best), **preds})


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
