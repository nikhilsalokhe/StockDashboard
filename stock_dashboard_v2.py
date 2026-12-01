"""
Stock Analysis Dashboard v9: analysis + scanner with time frames and price range

Setup:
    python -m pip install --upgrade streamlit yfinance pandas numpy scikit-learn plotly feedparser vaderSentiment
Run:
    python -m streamlit run stock_dashboard_v9.py

Tickers: NSE -> RELIANCE.NS | BSE -> 500325.BO | US -> AAPL
Best used AFTER market close (3:30 PM IST) so the last candle is complete.
Educational only. Not SEBI-registered investment advice.
"""
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import feedparser
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Stock Analysis Dashboard v9", layout="wide")

CACHE_DIR = Path(__file__).parent / ".stock_cache"
CACHE_DIR.mkdir(exist_ok=True)

CONTEXT = {"nifty": ["^NSEI"], "vix": ["^INDIAVIX"], "usdinr": ["INR=X", "USDINR=X"],
           "spx": ["^GSPC"], "crude": ["CL=F"]}

BUY_THR, EXIT_THR = 0.55, 0.50  # probability thresholds used for signals + backtest


# ======================= DATA =======================
def _clean_index(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def _download(sym: str, years: int, tries: int = 3, timeout: int = 30) -> pd.DataFrame:
    for i in range(tries):
        try:
            df = yf.download(sym, period=f"{years}y", auto_adjust=True,
                             progress=False, timeout=timeout)
            if df is not None and not df.empty:
                return df
        except Exception:
            pass
        time.sleep(1.5 * (i + 1))
    try:
        df = yf.Ticker(sym).history(period=f"{years}y", auto_adjust=True)
        if df is not None and not df.empty:
            return df
    except Exception:
        pass
    return pd.DataFrame()


def get_series(syms, years: int):
    for sym in ([syms] if isinstance(syms, str) else syms):
        safe = sym.replace("^", "_").replace("=", "_").replace("/", "_")
        path = CACHE_DIR / f"{safe}.csv"
        raw = _download(sym, years)
        if not raw.empty:
            df = _clean_index(raw)
            try:
                df.to_csv(path)
            except Exception:
                pass
            return df, "live"
        if path.exists():
            try:
                df = pd.read_csv(path, index_col=0, parse_dates=True)
                df.index = pd.to_datetime(df.index).normalize()
                if not df.empty:
                    return df, "disk"
            except Exception:
                pass
    return pd.DataFrame(), "none"


@st.cache_data(ttl=900, show_spinner="Downloading price history...")
def load_prices(ticker: str, years: int):
    df, source = get_series(ticker, years)
    if df.empty:
        raise RuntimeError("no data")
    before = len(df)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Close"] > 0) & (df["High"] >= df["Low"])]
    removed = before - len(df)
    big_moves = int((df["Close"].pct_change().abs() > 0.20).sum())
    stale_days = (pd.Timestamp.now().normalize() - df.index[-1]).days
    live_diff = None
    if source == "live":
        try:
            live = yf.Ticker(ticker).fast_info["last_price"]
            live_diff = (live / df["Close"].iloc[-1] - 1) * 100
        except Exception:
            pass
    return df, {"removed": removed, "stale_days": stale_days, "live_diff": live_diff,
                "big_moves": big_moves, "source": source}


@st.cache_data(ttl=900, show_spinner="Downloading market context...")
def load_context(years: int):
    frames, failed, from_disk = {}, [], []
    for name, syms in CONTEXT.items():
        df, source = get_series(syms, years)
        if df.empty:
            failed.append(name)
        else:
            frames[name] = df["Close"]
            if source == "disk":
                from_disk.append(name)
    if not frames:
        raise RuntimeError("no context")
    return pd.DataFrame(frames), failed, from_disk


def safe_context(years: int):
    try:
        return load_context(years)
    except Exception:
        return pd.DataFrame(), list(CONTEXT), []


@st.cache_data(ttl=900)
def load_news(terms: tuple, per_query: int = 15) -> pd.DataFrame:
    sia = SentimentIntensityAnalyzer()
    sia.lexicon.update({"surge": 2.5, "rally": 2.2, "upgrade": 2.0, "beat": 1.5,
                        "record": 1.5, "plunge": -2.8, "slump": -2.3, "downgrade": -2.0,
                        "probe": -1.8, "fraud": -3.0, "miss": -1.5, "selloff": -2.2})
    rows, seen = [], set()
    for t in terms:
        url = ("https://news.google.com/rss/search?q=" + urllib.parse.quote(t)
               + "&hl=en-IN&gl=IN&ceid=IN:en")
        try:
            entries = feedparser.parse(url).entries[:per_query]
        except Exception:
            entries = []
        for e in entries:
            key = e.title.lower()[:60]
            if key in seen:
                continue
            seen.add(key)
            try:
                pub = parsedate_to_datetime(e.get("published"))
                if pub.tzinfo is None:
                    pub = pub.replace(tzinfo=timezone.utc)
            except Exception:
                pub = datetime.now(timezone.utc)
            age_h = max((datetime.now(timezone.utc) - pub).total_seconds() / 3600, 0)
            rows.append({"title": e.title, "published": pub, "link": e.link,
                         "sentiment": sia.polarity_scores(e.title)["compound"],
                         "weight": float(np.exp(-age_h / 48))})
    return pd.DataFrame(rows)


# ======================= FEATURES =======================
def build_features(px: pd.DataFrame, ctx: pd.DataFrame) -> pd.DataFrame:
    d = px.copy()
    c = d["Close"]
    d["ret1"] = c.pct_change()
    d["ret5"] = c.pct_change(5)
    d["ret10"] = c.pct_change(10)
    d["ret20"] = c.pct_change(20)
    d["sma20"] = c.rolling(20).mean()
    d["sma50"] = c.rolling(50).mean()
    d["dist_sma20"] = c / d["sma20"] - 1
    d["dist_sma50"] = c / d["sma50"] - 1

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))

    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_sig"] = d["macd"].ewm(span=9, adjust=False).mean()
    d["macd_hist"] = d["macd"] - d["macd_sig"]

    std20 = c.rolling(20).std()
    d["bb_pos"] = (c - (d["sma20"] - 2 * std20)) / (4 * std20)
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(),
                    (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["atr_pct"] = tr.rolling(14).mean() / c
    d["vol20"] = d["ret1"].rolling(20).std()
    d["gap"] = d["Open"] / c.shift() - 1
    d["vol_ratio"] = d["Volume"] / d["Volume"].rolling(20).mean().replace(0, np.nan)
    d["dow"] = d.index.dayofweek

    if not ctx.empty:
        ctx = ctx.reindex(d.index).ffill(limit=3)
        for name in ctx.columns:
            d[f"{name}_ret1"] = ctx[name].pct_change()
        if "nifty" in ctx:
            d["rel_strength5"] = d["ret5"] - ctx["nifty"].pct_change(5)
        if "vix" in ctx:
            d["vix_level"] = ctx["vix"]

    d["target"] = (c.shift(-1) > c).astype(int)
    return d.replace([np.inf, -np.inf], np.nan)


BASE_FEATURES = ["ret1", "ret5", "ret10", "ret20", "dist_sma20", "dist_sma50", "rsi",
                 "macd_hist", "bb_pos", "atr_pct", "vol20", "gap", "vol_ratio", "dow"]


def feature_list(d: pd.DataFrame):
    extra = [f"{n}_ret1" for n in CONTEXT] + ["rel_strength5", "vix_level"]
    cols = BASE_FEATURES + [f for f in extra if f in d.columns]
    return [f for f in cols if d[f].isna().mean() < 0.10]


# ======================= MODEL =======================
def make_models():
    gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.04, max_iter=150,
                                        l2_regularization=1.0, random_state=42)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
    return [gb, lr]


def ensemble_proba(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], axis=0)


@st.cache_data(ttl=900, show_spinner="Training model...")
def evaluate_and_predict(d: pd.DataFrame, feats: tuple):
    feats = list(feats)
    data = d.dropna(subset=feats)
    hist = data.iloc[:-1]
    X, y = hist[feats].values, hist["target"].values
    oos_p, oos_y, oos_idx = [], [], []
    for tr, te in TimeSeriesSplit(n_splits=5, test_size=max(60, len(hist) // 8)).split(X):
        ms = make_models()
        for m in ms:
            m.fit(X[tr], y[tr])
        oos_p.append(ensemble_proba(ms, X[te]))
        oos_y.append(y[te])
        oos_idx.append(hist.index[te])
    p, yt = np.concatenate(oos_p), np.concatenate(oos_y)
    pred = (p >= 0.5).astype(int)
    conf = np.abs(p - 0.5) >= 0.05
    stats = {
        "acc": accuracy_score(yt, pred),
        "baseline": max(yt.mean(), 1 - yt.mean()),
        "brier": brier_score_loss(yt, p),
        "brier_base": brier_score_loss(yt, np.full_like(p, yt.mean())),
        "conf_acc": accuracy_score(yt[conf], pred[conf]) if conf.sum() >= 20 else None,
        "conf_n": int(conf.sum()), "n": len(yt),
    }
    final = make_models()
    for m in final:
        m.fit(X, y)
    prob_up = float(ensemble_proba(final, data[feats].iloc[[-1]].values)[0])
    oos = pd.Series(p, index=pd.DatetimeIndex(np.concatenate([i.values for i in oos_idx])))
    return prob_up, stats, oos


# ======================= BACKTEST =======================
def backtest(d: pd.DataFrame, oos: pd.Series, round_trip_cost: float):
    df = pd.DataFrame({"p": oos})
    df["ret_next"] = d["Close"].pct_change().shift(-1).reindex(df.index)
    df = df.dropna()
    pos, cur = [], 0
    for p in df["p"]:
        if cur == 0 and p >= BUY_THR:
            cur = 1
        elif cur == 1 and p < EXIT_THR:
            cur = 0
        pos.append(cur)
    df["pos"] = pos
    changes = df["pos"].diff().abs().fillna(df["pos"].iloc[0])
    df["strat"] = df["pos"] * df["ret_next"] - changes * round_trip_cost / 2
    df["eq_strat"] = (1 + df["strat"]).cumprod()
    df["eq_bh"] = (1 + df["ret_next"]).cumprod()

    block = (df["pos"].diff().fillna(df["pos"].iloc[0]) != 0).cumsum()
    trade_rets = [(1 + g["strat"]).prod() - 1 for _, g in df[df["pos"] == 1].groupby(block)]
    dd = (df["eq_strat"] / df["eq_strat"].cummax() - 1).min()
    return df, {
        "strat": df["eq_strat"].iloc[-1] - 1,
        "bh": df["eq_bh"].iloc[-1] - 1,
        "trades": len(trade_rets),
        "win_rate": float(np.mean([r > 0 for r in trade_rets])) if trade_rets else None,
        "in_market": float(df["pos"].mean()),
        "max_dd": float(dd),
        "days": len(df),
    }


# ======================= TRADE PLAN =======================
def trade_plan(last, combined, model_ok, avg_sent):
    score, checks = 0.0, []
    if model_ok:
        if combined >= BUY_THR:
            score += 2
            checks.append((True, f"AI model: {combined * 100:.0f}% chance the price goes up tomorrow"))
        elif combined <= 0.45:
            score -= 2
            checks.append((False, f"AI model: only {combined * 100:.0f}% chance the price goes up tomorrow"))
        else:
            checks.append((None, f"AI model is unsure ({combined * 100:.0f}% chance of going up)"))
    else:
        checks.append((None, "AI model is not reliable for this stock, so it is ignored"))

    if last["Close"] > last["sma50"]:
        score += 1
        checks.append((True, "Trend is UP (price is above its 50-day average)"))
    else:
        score -= 1
        checks.append((False, "Trend is DOWN (price is below its 50-day average)"))

    if last["macd_hist"] > 0:
        score += 1
        checks.append((True, "Momentum is getting stronger"))
    else:
        score -= 1
        checks.append((False, "Momentum is getting weaker"))

    if last["rsi"] < 35:
        score += 1
        checks.append((True, f"Price fell a lot recently (RSI {last['rsi']:.0f}), a bounce is possible"))
    elif last["rsi"] > 70:
        score -= 1
        checks.append((False, f"Price rose too fast (RSI {last['rsi']:.0f}), a pullback is possible"))
    else:
        checks.append((None, f"Price speed is normal (RSI {last['rsi']:.0f})"))

    if avg_sent > 0.15:
        score += 0.5
        checks.append((True, "Recent news is mostly positive"))
    elif avg_sent < -0.15:
        score -= 0.5
        checks.append((False, "Recent news is mostly negative"))
    else:
        checks.append((None, "Recent news is neutral"))

    action = "BUY" if score >= 3 else "SELL / AVOID" if score <= -3 else "WAIT"
    price = float(last["Close"])
    atr = float(last["atr_pct"]) * price
    return {
        "action": action, "score": score, "checks": checks, "price": price,
        "entry_low": price - 0.5 * atr, "entry_high": price,
        "stop": price - 1.5 * atr, "t1": price + 2 * atr, "t2": price + 3 * atr,
        "rr": (2 * atr) / (1.5 * atr), "atr": atr,
    }


import numpy as np
import pandas as pd

# ======================= INTRADAY LOGIC =======================
ORB_BARS = {"1m": 30, "5m": 6, "15m": 2}  # opening range = first 30 minutes


def intraday_features(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    d = df.copy()
    d["day"] = d.index.normalize()
    c = d["Close"]
    g = d.groupby("day")

    tp = (d["High"] + d["Low"] + c) / 3
    vol_cum = g["Volume"].cumsum().replace(0, np.nan)
    d["vwap"] = (tp * d["Volume"]).groupby(d["day"]).cumsum() / vol_cum

    d["ema9"] = c.ewm(span=9, adjust=False).mean()
    d["ema21"] = c.ewm(span=21, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["macd_hist"] = macd - macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([d["High"] - d["Low"], (d["High"] - c.shift()).abs(),
                    (d["Low"] - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["vol_ratio"] = d["Volume"] / d["Volume"].rolling(20).mean().replace(0, np.nan)

    d["bar_no"] = g.cumcount()
    n = ORB_BARS.get(interval, 2)
    d["orb_hi"] = d["High"].where(d["bar_no"] < n).groupby(d["day"]).transform("max")
    d["orb_lo"] = d["Low"].where(d["bar_no"] < n).groupby(d["day"]).transform("min")
    d["orb_done"] = d["bar_no"] >= n

    s = np.zeros(len(d))
    s += np.where(d["vwap"].isna(), 0, np.where(c > d["vwap"], 1, -1))
    s += np.where(d["ema9"] > d["ema21"], 1, -1)
    s += np.where(d["macd_hist"] > 0, 1, -1)
    rsi = d["rsi"]
    s += np.select([(rsi > 55) & (rsi <= 75), (rsi < 45) & (rsi >= 25)], [1, -1], 0)
    s += np.where(d["orb_done"] & (c > d["orb_hi"]), 1, 0)
    s += np.where(d["orb_done"] & (c < d["orb_lo"]), -1, 0)
    s += np.where(d["vol_ratio"] > 1.5, 0.5 * np.sign(c.pct_change().fillna(0)), 0)
    d["score"] = s
    d.loc[d["atr"].isna() | rsi.isna(), "score"] = np.nan
    return d


def prev_day_levels(d: pd.DataFrame):
    days = d["day"].unique()
    if len(days) < 2:
        return None
    prev = d[d["day"] == days[-2]]
    H, L, C = prev["High"].max(), prev["Low"].min(), prev["Close"].iloc[-1]
    P = (H + L + C) / 3
    return {"P": P, "R1": 2 * P - L, "S1": 2 * P - H, "R2": P + (H - L), "S2": P - (H - L),
            "PDH": H, "PDL": L, "PDC": C}


def intraday_plan(last, thr: float):
    score = float(last["score"])
    action = "BUY" if score >= thr else "SELL (SHORT)" if score <= -thr else "WAIT"
    sign = -1 if action.startswith("SELL") else 1
    price, atr = float(last["Close"]), float(last["atr"])
    return {"action": action, "score": score, "price": price, "atr": atr, "sign": sign,
            "stop": price - sign * 1.5 * atr,
            "t1": price + sign * 2 * atr, "t2": price + sign * 3.5 * atr}


def intraday_checks(last):
    checks = []
    vw = last["vwap"]
    if pd.notna(vw):
        up = last["Close"] > vw
        checks.append((bool(up), "Price is above VWAP (buyers in control)" if up
                       else "Price is below VWAP (sellers in control)"))
    up = last["ema9"] > last["ema21"]
    checks.append((bool(up), "Short-term trend is UP (fast average above slow)" if up
                   else "Short-term trend is DOWN (fast average below slow)"))
    up = last["macd_hist"] > 0
    checks.append((bool(up), "Momentum is getting stronger" if up else "Momentum is getting weaker"))
    r = last["rsi"]
    if 55 < r <= 75:
        checks.append((True, f"Buying pressure is healthy (RSI {r:.0f})"))
    elif 25 <= r < 45:
        checks.append((False, f"Selling pressure is high (RSI {r:.0f})"))
    elif r > 75:
        checks.append((None, f"Price rose very fast (RSI {r:.0f}), a pullback is possible"))
    elif r < 25:
        checks.append((None, f"Price fell very fast (RSI {r:.0f}), a bounce is possible"))
    else:
        checks.append((None, f"Buying and selling are balanced (RSI {r:.0f})"))
    if last["orb_done"]:
        if last["Close"] > last["orb_hi"]:
            checks.append((True, "Price broke ABOVE the first 30-minute high (breakout)"))
        elif last["Close"] < last["orb_lo"]:
            checks.append((False, "Price broke BELOW the first 30-minute low (breakdown)"))
        else:
            checks.append((None, "Price is still inside the first 30-minute range"))
    else:
        checks.append((None, "Still inside the first 30 minutes, signals are less reliable"))
    if pd.notna(last["vol_ratio"]) and last["vol_ratio"] > 1.5:
        checks.append((None, f"Volume is {last['vol_ratio']:.1f}x normal (strong interest)"))
    return checks


def intraday_backtest(d: pd.DataFrame, thr: float, cost_rt: float, max_per_day: int = 2):
    """Enter at next candle open after a signal; exit at stop, target or last candle of the day."""
    trades = []
    for day, g in d.groupby("day"):
        o, h, l, c = g["Open"].values, g["High"].values, g["Low"].values, g["Close"].values
        sc, at, done = g["score"].values, g["atr"].values, g["orb_done"].values
        n, i, count = len(g), 0, 0
        while i < n - 3 and count < max_per_day:
            if not done[i] or np.isnan(sc[i]) or abs(sc[i]) < thr or not at[i] > 0:
                i += 1
                continue
            direction = 1 if sc[i] > 0 else -1
            entry = o[i + 1]
            stop = entry - direction * 1.5 * at[i]
            target = entry + direction * 2 * at[i]
            exit_px, reason, j_exit = c[n - 1], "time", n - 1
            for j in range(i + 1, n):
                if direction == 1:
                    if l[j] <= stop:
                        exit_px, reason, j_exit = stop, "stop", j
                        break
                    if h[j] >= target:
                        exit_px, reason, j_exit = target, "target", j
                        break
                else:
                    if h[j] >= stop:
                        exit_px, reason, j_exit = stop, "stop", j
                        break
                    if l[j] <= target:
                        exit_px, reason, j_exit = target, "target", j
                        break
            ret = direction * (exit_px - entry) / entry - cost_rt
            trades.append({"day": day, "side": "BUY" if direction == 1 else "SELL",
                           "entry": entry, "exit": exit_px, "ret": ret, "exit_reason": reason})
            count += 1
            i = j_exit + 1
    tr = pd.DataFrame(trades)
    if tr.empty:
        return tr, None
    eq = (1 + tr["ret"]).cumprod()
    wins = tr.loc[tr["ret"] > 0, "ret"].sum()
    losses = -tr.loc[tr["ret"] <= 0, "ret"].sum()
    return tr, {"n": len(tr), "win": float((tr["ret"] > 0).mean()), "avg": float(tr["ret"].mean()),
                "total": float(eq.iloc[-1] - 1), "pf": float(wins / losses) if losses > 0 else float("inf"),
                "max_dd": float((eq / eq.cummax() - 1).min()), "eq": eq,
                "days": int(d["day"].nunique())}


# ======================= LONG-TERM LOGIC =======================
def long_term_stats(close: pd.Series, nifty: pd.Series = None):
    close = close.dropna()
    out = {"price": float(close.iloc[-1])}

    def cagr(yrs):
        n = int(252 * yrs)
        if len(close) <= n:
            return None
        return float((close.iloc[-1] / close.iloc[-1 - n]) ** (1 / yrs) - 1)

    out["cagr1"], out["cagr3"], out["cagr5"] = cagr(1), cagr(3), cagr(5)
    ret = close.pct_change().dropna()
    out["vol"] = float(ret.tail(756).std() * np.sqrt(252))
    dd = close / close.cummax() - 1
    out["max_dd"], out["from_ath"] = float(dd.min()), float(dd.iloc[-1])
    out["sma50"] = float(close.rolling(50).mean().iloc[-1])
    out["sma200"] = float(close.rolling(200).mean().iloc[-1])
    out["hi52"], out["lo52"] = float(close.tail(252).max()), float(close.tail(252).min())
    r3 = close.pct_change(756).dropna()
    out["roll3"] = (float(r3.quantile(0.25)), float(r3.quantile(0.5)), float(r3.quantile(0.75))) \
        if len(r3) > 150 else None
    out["rel1"] = None
    if nifty is not None and len(nifty) > 260 and len(close) > 260:
        out["rel1"] = float(close.iloc[-1] / close.iloc[-253] - nifty.iloc[-1] / nifty.iloc[-253])
    return out


def _num(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def long_term_checks(s: dict, f: dict):
    """Returns (checks, ratio, n). checks = list of (ok, text, category)."""
    checks, score, n = [], 0.0, 0

    def add(ok, text, cat):
        nonlocal score, n
        checks.append((ok, text, cat))
        if ok is True:
            score += 1
            n += 1
        elif ok is False:
            score -= 1
            n += 1

    T = "Price trend"
    add(s["price"] > s["sma200"],
        "Price is above its 200-day average (long-term uptrend)" if s["price"] > s["sma200"]
        else "Price is below its 200-day average (long-term weakness)", T)
    gc = s["sma50"] > s["sma200"]
    add(gc, "50-day average is above 200-day average (healthy)" if gc
        else "50-day average is below 200-day average (weak)", T)
    fa = s["from_ath"]
    if fa > -0.25:
        add(True, f"Only {abs(fa) * 100:.0f}% below its highest price", T)
    elif fa < -0.40:
        add(False, f"Down {abs(fa) * 100:.0f}% from its highest price", T)
    else:
        add(None, f"Down {abs(fa) * 100:.0f}% from its highest price", T)
    if s["rel1"] is not None:
        add(s["rel1"] > 0, f"Last 1 year: {'beat' if s['rel1'] > 0 else 'lagged'} Nifty 50 by {abs(s['rel1']) * 100:.0f}%", T)
    if s["cagr3"] is not None:
        c3 = s["cagr3"]
        add(True if c3 > 0.12 else False if c3 < 0.06 else None,
            f"Grew {c3 * 100:.0f}% per year over the last 3 years", T)

    V = "Valuation"
    pe = _num(f.get("trailingPE"))
    if pe is not None:
        add(True if pe < 25 else False if pe > 50 else None,
            f"P/E ratio is {pe:.1f} ({'reasonable' if pe < 25 else 'expensive' if pe > 50 else 'average'})", V)

    Q = "Business quality"
    roe = _num(f.get("returnOnEquity"))
    if roe is not None:
        add(True if roe > 0.15 else False if roe < 0.08 else None,
            f"Return on equity is {roe * 100:.0f}% ({'strong' if roe > 0.15 else 'weak' if roe < 0.08 else 'okay'})", Q)
    de = _num(f.get("debtToEquity"))
    if de is not None and f.get("sector") != "Financial Services":
        de = de / 100
        add(True if de < 1 else False if de > 2 else None,
            f"Debt is {de:.1f}x its equity ({'low' if de < 1 else 'high' if de > 2 else 'moderate'})", Q)
    pm = _num(f.get("profitMargins"))
    if pm is not None:
        add(True if pm > 0.10 else False if pm < 0.03 else None,
            f"Profit margin is {pm * 100:.0f}%", Q)

    G = "Business growth"
    rg = _num(f.get("revenueGrowth"))
    if rg is not None:
        add(True if rg > 0.10 else False if rg < 0 else None, f"Sales growth is {rg * 100:.0f}%", G)
    eg = _num(f.get("earningsGrowth"))
    if eg is not None:
        add(True if eg > 0.10 else False if eg < 0 else None, f"Profit growth is {eg * 100:.0f}%", G)

    return checks, (score / n if n else 0.0), n


def sip_simulation(close: pd.Series, monthly_amt: float, years: int):
    s = close.dropna()
    s = s[s.index >= s.index[-1] - pd.DateOffset(years=years)]
    first = s.groupby([s.index.year, s.index.month]).head(1)
    if len(first) < 3:
        return None
    units = (monthly_amt / first).cumsum()
    curve = pd.DataFrame({"invested": monthly_amt * np.arange(1, len(first) + 1),
                          "value": units * first.values}, index=first.index)
    n, invested = len(first), monthly_amt * len(first)
    value = float(units.iloc[-1] * s.iloc[-1])

    def fv(r):
        return monthly_amt * (n if abs(r) < 1e-9 else ((1 + r) ** n - 1) / r * (1 + r))

    lo, hi = -0.5, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fv(mid) < value else (lo, mid)
    return {"invested": float(invested), "value": value, "gain": value / invested - 1,
            "annual": float((1 + lo) ** 12 - 1), "months": n, "curve": curve}


# ======================= SHORT-TERM (1-5 DAYS) TAB =======================
def render_swing(ticker, years, name, cost_pct):
    try:
        px_df, q = load_prices(ticker, years)
    except Exception:
        st.error("Could not download data for this ticker and no saved copy exists. "
                 "Check your internet connection / VPN and the ticker (NSE needs .NS, BSE needs .BO), "
                 "then press 'Refresh data'.")
        return

    if len(px_df) < 250:
        st.error(f"Only {len(px_df)} days of data found. Need at least 250. Try a longer history or another ticker.")
        return

    ctx, failed_ctx, disk_ctx = safe_context(years)
    d = build_features(px_df, ctx)
    feats = feature_list(d)
    last, prev = d.iloc[-1], d.iloc[-2]
    chg = (last["Close"] / prev["Close"] - 1) * 100

    if q["source"] == "disk":
        st.warning("Yahoo Finance could not be reached. Showing the last saved copy of the data, which may be old.")
    if failed_ctx:
        st.info(f"Skipped market-context series that failed to download: {', '.join(failed_ctx)}. "
                "The dashboard still works without them.")
    with st.expander("Data quality checks", expanded=(q["stale_days"] or 0) > 4):
        st.write(f"Rows: {len(px_df)} | Bad rows removed: {q['removed']} | "
                 f"Moves above 20% in a day: {q['big_moves']} | "
                 f"Context series used: {', '.join(ctx.columns) if not ctx.empty else 'none'} | "
                 f"Model features: {len(feats)}")
        if q["stale_days"] is not None and q["stale_days"] > 4:
            st.warning(f"Latest data is {q['stale_days']} days old. Source may be lagging or the stock is suspended.")
        if q["live_diff"] is not None:
            if abs(q["live_diff"]) > 3:
                st.warning(f"Live quote differs from last close by {q['live_diff']:+.1f}% "
                           "(normal if the market is open; otherwise verify the data).")
            else:
                st.success(f"Live quote is within {q['live_diff']:+.2f}% of last close.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Last close ({d.index[-1].date()})", f"{last['Close']:.2f}", f"{chg:+.2f}%")
    c2.metric("RSI (14)", f"{last['rsi']:.1f}")
    c3.metric("52-week high", f"{d['Close'].tail(252).max():.2f}")
    c4.metric("52-week low", f"{d['Close'].tail(252).min():.2f}")

    try:
        prob_up, s, oos = evaluate_and_predict(d, tuple(feats))
    except Exception as e:
        st.error(f"Model could not be trained: {e}")
        return

    news = load_news((f"{name} share price", f"{name} stock news", f"{name} results"))
    avg_sent = float(np.average(news["sentiment"], weights=news["weight"])) if not news.empty else 0.0
    combined = float(np.clip(prob_up + 0.04 * avg_sent, 0, 1))
    model_ok = s["acc"] > s["baseline"] + 0.015

    # ---- Buy / Sell plan ----
    plan = trade_plan(last, combined, model_ok, avg_sent)
    bt, bts = backtest(d, oos, cost_pct / 100)
    sym = "₹" if ticker.endswith((".NS", ".BO")) else "$"


    def money(x):
        return f"{sym}{x:,.2f}"


    def pct_from(x, base):
        return f"{(x / base - 1) * 100:+.1f}%"


    def html(s):
        st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


    html("""<style>
    .hero{border-radius:18px;padding:22px 26px;color:#fff;margin-bottom:12px}
    .hero .big{font-size:3.2rem;font-weight:800;line-height:1.1}
    .hero .sub{font-size:1.25rem;font-weight:600;margin-top:4px}
    .hero .meta{font-size:.9rem;opacity:.92;margin-top:10px}
    .meter{position:relative;height:12px;border-radius:8px;margin-top:18px;
    background:linear-gradient(90deg,#ef4444,#f59e0b,#22c55e);box-shadow:0 0 0 2px rgba(255,255,255,.6)}
    .marker{position:absolute;top:-6px;width:6px;height:24px;background:#fff;border-radius:3px;
    box-shadow:0 0 0 2px rgba(0,0,0,.55)}
    .mlabels{display:flex;justify-content:space-between;font-size:.8rem;font-weight:600;margin-top:6px}
    .pcard{border-radius:12px;padding:14px 16px;background:rgba(128,128,128,.13);min-height:150px}
    .pt{font-size:.78rem;font-weight:700;letter-spacing:.05em;opacity:.8}
    .pb{font-size:1.45rem;font-weight:800;margin:8px 0}
    .ps{font-size:.86rem;opacity:.88}
    .chk{padding:5px 0;font-size:.95rem}
    </style>""")

    THEME = {
        "BUY": ("#15803d", "#22c55e", "🟢", "BUY", "Good time to buy"),
        "WAIT": ("#b45309", "#f59e0b", "🟡", "WAIT", "Not the right time. Be patient."),
        "SELL / AVOID": ("#b91c1c", "#ef4444", "🔴", "SELL", "Sell if you own it. Stay away if you don't."),
    }
    c_dark, c_light, emoji, word, tagline = THEME[plan["action"]]
    meter_pos = min(max((plan["score"] + 5.5) / 11 * 100, 2), 98)
    stars = 1 + int(model_ok) + int(bts["strat"] > bts["bh"])
    star_txt = "⭐" * stars + "☆" * (3 - stars)

    st.subheader("🎯 Buy / Sell plan")
    html(f"""<div class="hero" style="background:linear-gradient(135deg,{c_dark},{c_light})">
    <div class="meta">{ticker} &nbsp;|&nbsp; Last price {money(plan['price'])} &nbsp;|&nbsp; Closing date {d.index[-1].date()}</div>
    <div class="big">{emoji} {word}</div>
    <div class="sub">{tagline}</div>
    <div class="meter"><div class="marker" style="left:calc({meter_pos:.0f}% - 3px)"></div></div>
    <div class="mlabels"><span>SELL</span><span>WAIT</span><span>BUY</span></div>
    <div class="meta">Past reliability on this stock: {star_txt} &nbsp;|&nbsp; Signal is for the next trading day</div>
    </div>""")

    if plan["action"] == "BUY":
        st.success("**In simple words:** the price looks likely to rise. Buy inside the green zone, "
                   "always keep the stop-loss, and book profit at the targets.")
    elif plan["action"] == "WAIT":
        st.warning("**In simple words:** the signals are mixed. Waiting is also a decision. "
                   "Check again after tomorrow's market close (3:30 PM IST).")
    else:
        st.error("**In simple words:** the price looks likely to fall. If you own this stock, think about selling. "
                 "If you don't own it, avoid buying now.")

    dim = plan["action"] != "BUY"
    if dim:
        st.caption("The levels below are for reference only. The signal is not BUY right now.")
    k1, k2, k3 = st.columns(3)
    op = "0.5" if dim else "1"
    with k1:
        html(f"""<div class="pcard" style="border-left:6px solid #22c55e;opacity:{op}">
    <div class="pt">1️⃣ BUY ZONE</div>
    <div class="pb">{money(plan['entry_low'])} to {money(plan['entry_high'])}</div>
    <div class="ps">Place your buy order inside this price range.</div></div>""")
    with k2:
        html(f"""<div class="pcard" style="border-left:6px solid #ef4444;opacity:{op}">
    <div class="pt">2️⃣ STOP-LOSS (SAFETY EXIT)</div>
    <div class="pb">{money(plan['stop'])} <small>({pct_from(plan['stop'], plan['price'])})</small></div>
    <div class="ps">If the price closes below this, sell to stop a bigger loss.</div></div>""")
    with k3:
        html(f"""<div class="pcard" style="border-left:6px solid #3b82f6;opacity:{op}">
    <div class="pt">3️⃣ TAKE PROFIT</div>
    <div class="pb">{money(plan['t1'])} <small>({pct_from(plan['t1'], plan['price'])})</small></div>
    <div class="ps">Sell half here. Sell the rest near {money(plan['t2'])} ({pct_from(plan['t2'], plan['price'])}).</div></div>""")

    # ---- Price ladder chart ----
    recent = d["Close"].tail(40)
    lad = go.Figure()
    lad.add_trace(go.Scatter(x=recent.index, y=recent.values, mode="lines", name="Price",
                             line=dict(width=3, color="#6366f1")))
    lad.add_hrect(y0=plan["entry_low"], y1=plan["entry_high"], fillcolor="#22c55e", opacity=0.25,
                  line_width=0, annotation_text="Buy zone", annotation_position="top left")
    lad.add_hline(y=plan["stop"], line_color="#ef4444", line_dash="dash",
                  annotation_text=f"Stop-loss {money(plan['stop'])}", annotation_position="bottom left")
    lad.add_hline(y=plan["t1"], line_color="#3b82f6", line_dash="dot",
                  annotation_text=f"Target 1 {money(plan['t1'])}", annotation_position="top left")
    lad.add_hline(y=plan["t2"], line_color="#1d4ed8", line_dash="dot",
                  annotation_text=f"Target 2 {money(plan['t2'])}", annotation_position="top left")
    lad.update_layout(height=340, margin=dict(t=10, b=10), showlegend=False,
                      yaxis_title=f"Price ({sym})")
    st.plotly_chart(lad, use_container_width=True)

    # ---- Checklist + position size ----
    L, R = st.columns(2)
    with L:
        st.markdown("**Why this signal?**")
        for ok, text in plan["checks"]:
            icon = "✅" if ok is True else "❌" if ok is False else "➖"
            html(f'<div class="chk">{icon} {text}</div>')
        st.caption("✅ supports buying  |  ❌ supports selling  |  ➖ neutral")
    with R:
        st.markdown("**How many shares can I buy? (safe-size calculator)**")
        cap = st.number_input(f"Your total money ({sym})", 1000.0, 1e9, 100000.0, 10000.0, key="cap")
        risk_pct = st.slider("Max loss you accept on this trade (% of your money)", 0.5, 5.0, 1.0, 0.5, key="risk")
        per_share = max(plan["price"] - plan["stop"], 1e-9)
        shares = int(min(cap * risk_pct / 100 / per_share, cap / plan["price"]))
        if shares > 0:
            st.markdown(f"- Buy about **{shares} shares** (cost {money(shares * plan['price'])})\n"
                        f"- If stop-loss hits, you lose about **{money(shares * per_share)}**\n"
                        f"- If Target 1 is reached, you gain about **{money(shares * (plan['t1'] - plan['price']))}**")
        else:
            st.markdown("Your money is too small for even 1 share with this risk setting.")
        st.caption("Tip: professionals risk only 1% to 2% of their money on one trade.")

    with st.expander("How to read this section"):
        st.markdown("- **BUY / WAIT / SELL** is today's signal. The meter shows how strong it is.\n"
                    "- **Buy zone** is a sensible price range to enter.\n"
                    "- **Stop-loss** is your safety exit. Decide it before buying and do not move it down.\n"
                    "- **Targets** are where to book profit.\n"
                    "- **Reliability stars** show how well this method worked on this stock in the past "
                    "(more stars = better). No star rating guarantees future results.")

    # ---- Prediction stats ----
    st.subheader("Next-day outlook")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Model P(up)", f"{prob_up * 100:.1f}%")
    p2.metric("With news adj.", f"{combined * 100:.1f}%")
    p3.metric("Walk-forward accuracy", f"{s['acc'] * 100:.1f}%",
              f"baseline {s['baseline'] * 100:.1f}% ({s['n']} days)", delta_color="off")
    p4.metric("Accuracy when confident",
              f"{s['conf_acc'] * 100:.1f}%" if s["conf_acc"] else "n/a",
              f"{s['conf_n']} confident days", delta_color="off")
    if not model_ok:
        st.warning("Model does not clearly beat a naive guess on past unseen data, so the BUY/SELL plan relies on technical signals only.")
    if s["brier"] >= s["brier_base"]:
        st.info("Probability calibration is no better than the base rate, so the percentages are not reliable.")

    # ---- Backtest ----
    st.subheader("Backtest: what this strategy would have done")
    st.caption(f"Buy when model P(up) is {BUY_THR * 100:.0f}% or more, sell when it drops below {EXIT_THR * 100:.0f}%. "
               f"Tested only on days the model had not seen, with {cost_pct:.2f}% round-trip cost.")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Strategy return", f"{bts['strat'] * 100:+.1f}%")
    m2.metric("Buy & hold return", f"{bts['bh'] * 100:+.1f}%")
    m3.metric("Trades", f"{bts['trades']}")
    m4.metric("Win rate", f"{bts['win_rate'] * 100:.0f}%" if bts["win_rate"] is not None else "n/a")
    m5.metric("Max drawdown", f"{bts['max_dd'] * 100:.1f}%")
    if bts["strat"] <= bts["bh"]:
        st.info("On this stock the strategy did not beat simply holding. Use the plan with extra caution.")
    eq = go.Figure()
    eq.add_trace(go.Scatter(x=bt.index, y=bt["eq_strat"], name="Strategy"))
    eq.add_trace(go.Scatter(x=bt.index, y=bt["eq_bh"], name="Buy & hold"))
    eq.update_layout(height=300, margin=dict(t=10), yaxis_title="Growth of 1.0")
    st.plotly_chart(eq, use_container_width=True)

    # ---- Chart ----
    left, right = st.columns([2, 1])
    with left:
        view = d.tail(300)
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2],
                            vertical_spacing=0.03)
        fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"], low=view["Low"],
                                     close=view["Close"], name="Price"), row=1, col=1)
        fig.add_trace(go.Scatter(x=view.index, y=view["sma20"], name="SMA20"), row=1, col=1)
        fig.add_trace(go.Scatter(x=view.index, y=view["sma50"], name="SMA50"), row=1, col=1)
        prev_p = oos.shift(1)
        buys = oos[(oos >= BUY_THR) & (prev_p < BUY_THR)]
        sells = oos[(oos < EXIT_THR) & (prev_p >= EXIT_THR)]
        buys, sells = buys[buys.index.isin(view.index)], sells[sells.index.isin(view.index)]
        fig.add_trace(go.Scatter(x=buys.index, y=view.loc[buys.index, "Low"] * 0.985, mode="markers",
                                 marker=dict(symbol="triangle-up", size=11, color="green"),
                                 name="Past buy signal"), row=1, col=1)
        fig.add_trace(go.Scatter(x=sells.index, y=view.loc[sells.index, "High"] * 1.015, mode="markers",
                                 marker=dict(symbol="triangle-down", size=11, color="red"),
                                 name="Past sell signal"), row=1, col=1)
        fig.add_trace(go.Scatter(x=view.index, y=view["rsi"], name="RSI"), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", row=2, col=1)
        fig.add_trace(go.Bar(x=view.index, y=view["macd_hist"], name="MACD hist"), row=3, col=1)
        fig.update_layout(height=700, xaxis_rangeslider_visible=False, margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)

    with right:
        rsi = last["rsi"]
        sig = [("Price vs SMA50", "Bullish" if last["Close"] > last["sma50"] else "Bearish"),
               ("SMA20 vs SMA50", "Bullish" if last["sma20"] > last["sma50"] else "Bearish"),
               ("MACD", "Bullish" if last["macd_hist"] > 0 else "Bearish"),
               ("RSI", "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral"),
               ("Bollinger", "Near upper" if last["bb_pos"] > 0.9 else "Near lower" if last["bb_pos"] < 0.1 else "Mid-band"),
               ("News (recency-weighted)", "Positive" if avg_sent > 0.1 else "Negative" if avg_sent < -0.1 else "Neutral")]
        for col, label in [("nifty_ret1", "Nifty yesterday"), ("spx_ret1", "S&P 500 last session")]:
            if col in d and pd.notna(last[col]):
                sig.append((label, f"{last[col] * 100:+.2f}%"))
        if "vix_level" in d and pd.notna(last["vix_level"]):
            sig.append(("India VIX", f"{last['vix_level']:.1f}"))
        st.markdown("**Signal summary**")
        st.dataframe(pd.DataFrame(sig, columns=["Indicator", "Reading"]),
                     hide_index=True, use_container_width=True)
        st.markdown(f"**News sentiment:** {avg_sent:+.2f} from {len(news)} headlines")

    st.subheader("Latest news")
    if news.empty:
        st.info("No news found (or Google News could not be reached).")
    else:
        for _, r in news.sort_values("published", ascending=False).head(15).iterrows():
            icon = "🟢" if r["sentiment"] > 0.1 else "🔴" if r["sentiment"] < -0.1 else "⚪"
            st.markdown(f"{icon} [{r['title']}]({r['link']})  \n"
                        f"<small>{r['published']:%d %b %Y %H:%M} UTC</small>", unsafe_allow_html=True)

    st.caption("Predictions are probabilistic and often wrong. Past backtests do not guarantee future results. "
               "Not SEBI-registered investment advice. Never risk money you cannot afford to lose.")


# ======================= SHARED UI HELPERS =======================
def ui_html(s):
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


CSS = """<style>
.hero{border-radius:18px;padding:22px 26px;color:#fff;margin-bottom:12px}
.hero .big{font-size:3.2rem;font-weight:800;line-height:1.1}
.hero .sub{font-size:1.25rem;font-weight:600;margin-top:4px}
.hero .meta{font-size:.9rem;opacity:.92;margin-top:10px}
.meter{position:relative;height:12px;border-radius:8px;margin-top:18px;
background:linear-gradient(90deg,#ef4444,#f59e0b,#22c55e);box-shadow:0 0 0 2px rgba(255,255,255,.6)}
.marker{position:absolute;top:-6px;width:6px;height:24px;background:#fff;border-radius:3px;
box-shadow:0 0 0 2px rgba(0,0,0,.55)}
.mlabels{display:flex;justify-content:space-between;font-size:.8rem;font-weight:600;margin-top:6px}
.pcard{border-radius:12px;padding:14px 16px;background:rgba(128,128,128,.13);min-height:150px}
.pt{font-size:.78rem;font-weight:700;letter-spacing:.05em;opacity:.8}
.pb{font-size:1.4rem;font-weight:800;margin:8px 0}
.ps{font-size:.86rem;opacity:.88}
.chk{padding:5px 0;font-size:.95rem}
</style>"""


def currency(tk):
    return "₹" if tk.endswith((".NS", ".BO")) else "$"


def is_india(tk):
    return tk.endswith((".NS", ".BO"))


def hero(dark, light, emoji, word, tagline, top, bottom, meter_pos, labels=("SELL", "WAIT", "BUY")):
    ui_html(f"""<div class="hero" style="background:linear-gradient(135deg,{dark},{light})">
<div class="meta">{top}</div>
<div class="big">{emoji} {word}</div>
<div class="sub">{tagline}</div>
<div class="meter"><div class="marker" style="left:calc({meter_pos:.0f}% - 3px)"></div></div>
<div class="mlabels"><span>{labels[0]}</span><span>{labels[1]}</span><span>{labels[2]}</span></div>
<div class="meta">{bottom}</div>
</div>""")


def pcard(col, title, big, small, color, dim=False):
    with col:
        ui_html(f"""<div class="pcard" style="border-left:6px solid {color};opacity:{0.5 if dim else 1}">
<div class="pt">{title}</div><div class="pb">{big}</div><div class="ps">{small}</div></div>""")


def show_checks(checks):
    for item in checks:
        ok, text = item[0], item[1]
        icon = "✅" if ok is True else "❌" if ok is False else "➖"
        ui_html(f'<div class="chk">{icon} {text}</div>')


# ======================= INTRADAY DATA =======================
@st.cache_data(ttl=300, show_spinner="Downloading intraday data...")
def load_intraday(ticker: str, interval: str):
    period = "59d"  # Yahoo allows at most 60 days for 5m/15m candles
    df = pd.DataFrame()
    for i in range(3):
        try:
            df = yf.download(ticker, period=period, interval=interval, auto_adjust=True,
                             progress=False, timeout=30)
            if df is not None and not df.empty:
                break
        except Exception:
            pass
        time.sleep(1.5 * (i + 1))
    if df is None or df.empty:
        try:
            df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
        except Exception:
            df = pd.DataFrame()
    if df is None or df.empty:
        raise RuntimeError("no intraday data")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)  # keep the exchange's local clock time
    df.index = idx
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Close"] > 0) & (df["High"] >= df["Low"])]
    if "Volume" not in df:
        df["Volume"] = 0
    df["Volume"] = df["Volume"].fillna(0)
    return df


# ======================= INTRADAY TAB =======================
def render_intraday(ticker, name):
    sym = currency(ticker)
    money = lambda x: f"{sym}{x:,.2f}"
    st.markdown("**Intraday = buy and sell on the same day.** Positions are closed before the market closes. "
                "It is fast and risky, so the stop-loss below is a must.")
    c1, c2, c3 = st.columns(3)
    interval = c1.selectbox("Candle size", ["15m", "5m"], key="iv",
                            help="15m is calmer. 5m reacts faster but has more false signals.")
    thr = c2.slider("Signal strictness", 2.5, 4.5, 3.0, 0.5, key="ithr",
                    help="Higher means fewer but stronger signals.")
    cost = c3.number_input("Round-trip cost (%)", 0.0, 1.0, 0.06, 0.01, key="icost",
                           help="Brokerage + taxes for buy and sell together")

    try:
        raw = load_intraday(ticker, interval)
    except Exception:
        st.error("Could not download intraday data. Intraday data works for stocks and indexes on Yahoo Finance. "
                 "Check your connection and the ticker, then press 'Refresh data' in the sidebar.")
        return
    d = intraday_features(raw, interval)
    v = d.dropna(subset=["score"])
    if len(v) < 100:
        st.error("Not enough intraday candles to analyse this ticker.")
        return
    last = v.iloc[-1]
    last_day = d["day"].iloc[-1]
    today = d[d["day"] == last_day]
    plan = intraday_plan(last, thr)
    lv = prev_day_levels(d)

    # market status
    if is_india(ticker):
        now = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(hours=5, minutes=30)
        age_min = (now - d.index[-1]).total_seconds() / 60
        open_now = (now.weekday() < 5 and pd.Timestamp(now).normalize() == last_day and age_min < 40
                    and 9 * 60 + 15 <= now.hour * 60 + now.minute <= 15 * 60 + 30)
        if open_now:
            st.info(f"🟢 Market is OPEN. Last candle: {d.index[-1]:%d %b %H:%M} IST. "
                    "Yahoo data can be delayed by up to 15 minutes, so confirm on your broker's screen before trading.")
        else:
            st.info(f"⚪ Market is closed. Showing the last session ({last_day:%d %b %Y}). "
                    "Signals update when the market opens at 9:15 AM IST.")

    theme = {"BUY": ("#15803d", "#22c55e", "🟢", "BUY", "Buy now, sell later today"),
             "WAIT": ("#b45309", "#f59e0b", "🟡", "WAIT", "No clear trade right now"),
             "SELL (SHORT)": ("#b91c1c", "#ef4444", "🔴", "SELL (SHORT)", "Price is falling. Avoid buying.")}
    dk, lt, em, word, tag = theme[plan["action"]]
    pos = min(max((plan["score"] + 5.5) / 11 * 100, 2), 98)
    st.subheader("⚡ Intraday signal")
    hero(dk, lt, em, word, tag,
         f"{ticker} &nbsp;|&nbsp; Price {money(plan['price'])} &nbsp;|&nbsp; Candle {d.index[-1]:%d %b %H:%M}",
         f"Signal strength {plan['score']:+.1f} (needs {thr:+.1f} to trade) &nbsp;|&nbsp; "
         f"{interval} candles", pos)

    if plan["action"] == "BUY":
        st.success("**In simple words:** buyers are in control right now. Buy, keep the stop-loss, "
                   "and **close the trade before the market closes**.")
    elif plan["action"] == "WAIT":
        st.warning("**In simple words:** signals are mixed. The best intraday traders skip such moments. "
                   "Wait for a clear BUY or SELL.")
    else:
        st.error("**In simple words:** sellers are in control. Do **not** buy now. "
                 "Experienced traders can short-sell (MIS), but if you are new, just stay away.")

    dim = plan["action"] == "WAIT"
    if dim:
        st.caption("Levels below are for reference only. There is no trade signal right now.")
    side = "sell" if plan["action"].startswith("SELL") else "buy"
    k1, k2, k3, k4 = st.columns(4)
    pcard(k1, f"1️⃣ {side.upper()} AROUND", money(plan["price"]),
          f"Enter near the current price ({side} on the next candle).", "#22c55e", dim)
    pcard(k2, "2️⃣ STOP-LOSS", money(plan["stop"]),
          f"Exit if price hits this. Risk is about {abs(plan['price'] - plan['stop']) / plan['price'] * 100:.2f}%.",
          "#ef4444", dim)
    pcard(k3, "3️⃣ TARGETS", f"{money(plan['t1'])}",
          f"Book half here. Rest near {money(plan['t2'])}.", "#3b82f6", dim)
    exit_txt = "3:15 PM IST" if is_india(ticker) else "15 minutes before close"
    pcard(k4, "4️⃣ MUST EXIT BY", exit_txt, "Close the trade even if no target is hit. Never carry intraday trades overnight.",
          "#a855f7", False)

    # chart
    span = st.radio("Chart range", ["Latest session", "Last 3 sessions"], horizontal=True, key="ispan")
    view = today if span == "Latest session" else d[d["day"].isin(d["day"].unique()[-3:])]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.78, 0.22], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=view.index, open=view["Open"], high=view["High"], low=view["Low"],
                                 close=view["Close"], name="Price"), row=1, col=1)
    if view["vwap"].notna().any():
        fig.add_trace(go.Scatter(x=view.index, y=view["vwap"], name="VWAP", line=dict(color="#f59e0b", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["ema9"], name="EMA9", line=dict(width=1.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=view.index, y=view["ema21"], name="EMA21", line=dict(width=1.2)), row=1, col=1)
    if len(today) and pd.notna(today["orb_hi"].iloc[0]) and pd.notna(today["orb_lo"].iloc[0]):
        fig.add_hline(y=float(today["orb_hi"].iloc[0]), line_dash="dot", line_color="#22c55e",
                      annotation_text="30-min high", row=1, col=1)
        fig.add_hline(y=float(today["orb_lo"].iloc[0]), line_dash="dot", line_color="#ef4444",
                      annotation_text="30-min low", row=1, col=1)
    if plan["action"] != "WAIT":
        fig.add_hline(y=plan["stop"], line_dash="dash", line_color="#ef4444", annotation_text="Stop-loss", row=1, col=1)
        fig.add_hline(y=plan["t1"], line_dash="dash", line_color="#3b82f6", annotation_text="Target 1", row=1, col=1)
    fig.add_trace(go.Bar(x=view.index, y=view["Volume"], name="Volume", marker_color="#94a3b8"), row=2, col=1)
    if is_india(ticker):
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.55, 9.2], pattern="hour")])
    fig.update_layout(height=600, xaxis_rangeslider_visible=False, margin=dict(t=10),
                      legend=dict(orientation="h", y=1.04))
    st.plotly_chart(fig, use_container_width=True)

    L, R = st.columns(2)
    with L:
        st.markdown("**Why this signal?**")
        show_checks(intraday_checks(last))
        st.caption("✅ supports buying  |  ❌ supports selling  |  ➖ neutral")
    with R:
        st.markdown("**Key price levels for today**")
        rows = [("Day high", today["High"].max()), ("Day low", today["Low"].min())]
        if pd.notna(last["vwap"]):
            rows.insert(0, ("VWAP (average price paid today)", last["vwap"]))
        if lv:
            rows += [("Resistance 2 (R2)", lv["R2"]), ("Resistance 1 (R1)", lv["R1"]), ("Pivot", lv["P"]),
                     ("Support 1 (S1)", lv["S1"]), ("Support 2 (S2)", lv["S2"]),
                     ("Yesterday's high", lv["PDH"]), ("Yesterday's low", lv["PDL"])]
        st.dataframe(pd.DataFrame([(a, money(b)) for a, b in rows], columns=["Level", f"Price ({sym})"]),
                     hide_index=True, use_container_width=True)
        st.caption("Resistance = price may struggle to go above. Support = price may find buyers.")

    if is_india(ticker):
        with st.expander("Best times to trade (NSE / BSE)"):
            st.markdown("- **9:15 to 9:30 AM:** very volatile, beginners should only watch.\n"
                        "- **9:30 to 11:00 AM:** usually the best moves. Most good signals appear here.\n"
                        "- **11:30 AM to 1:30 PM:** slow, choppy market. Fewer trades.\n"
                        "- **1:30 to 3:00 PM:** second wave of movement.\n"
                        "- **3:15 PM:** close all intraday trades.")

    # position size
    with st.expander("How many shares can I trade? (safe-size calculator)"):
        cap = st.number_input(f"Your trading money ({sym})", 1000.0, 1e9, 100000.0, 10000.0, key="icap")
        rk = st.slider("Max loss you accept on this trade (% of your money)", 0.25, 3.0, 0.5, 0.25, key="irisk")
        per_share = max(abs(plan["price"] - plan["stop"]), 1e-9)
        shares = int(min(cap * rk / 100 / per_share, cap / plan["price"]))
        if shares > 0:
            st.markdown(f"- Trade about **{shares} shares** (value {money(shares * plan['price'])})\n"
                        f"- If stop-loss hits, you lose about **{money(shares * per_share)}**\n"
                        f"- If Target 1 is reached, you gain about **{money(shares * abs(plan['t1'] - plan['price']))}**")
        else:
            st.markdown("Your money is too small for even 1 share with this risk setting.")

    # backtest
    st.subheader("Backtest: how this method did in the last ~2 months")
    st.caption(f"Entered on the next candle after a signal of {thr:.1f} or more, exited at stop-loss, Target 1 or end of day. "
               f"Max 2 trades a day, {cost:.2f}% round-trip cost. Yahoo only provides about 2 months of intraday data, "
               "so this is a small sample.")
    tr, bs = intraday_backtest(d, thr, cost / 100)
    if bs is None:
        st.info("No trades were triggered in this period at this strictness level.")
    else:
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Trades", f"{bs['n']}")
        m2.metric("Win rate", f"{bs['win'] * 100:.0f}%")
        m3.metric("Avg per trade", f"{bs['avg'] * 100:+.2f}%")
        m4.metric("Total return", f"{bs['total'] * 100:+.1f}%")
        m5.metric("Profit factor", "∞" if bs["pf"] == float("inf") else f"{bs['pf']:.2f}",
                  help="Total profit divided by total loss. Above 1.3 is decent.")
        if bs["n"] < 15:
            st.warning("Very few trades, so these numbers are not reliable.")
        if bs["total"] <= 0 or bs["pf"] < 1:
            st.error("This method LOST money on this stock in the test period. Do not trade it live without a better edge.")
        eq = go.Figure(go.Scatter(y=bs["eq"].values, mode="lines", line=dict(width=3, color="#6366f1")))
        eq.update_layout(height=260, margin=dict(t=10), xaxis_title="Trade number", yaxis_title="Growth of 1.0")
        st.plotly_chart(eq, use_container_width=True)
        with st.expander("See individual trades"):
            show = tr.tail(30).copy()
            show["ret"] = (show["ret"] * 100).round(2).astype(str) + "%"
            st.dataframe(show.rename(columns={"ret": "result"}), hide_index=True, use_container_width=True)

    st.caption("Most intraday traders lose money. Always use the stop-loss and risk a small amount. "
               "Not SEBI-registered investment advice.")


# ======================= LONG-TERM DATA =======================
@st.cache_data(ttl=21600, show_spinner="Reading company fundamentals...")
def get_fundamentals(ticker: str):
    info = yf.Ticker(ticker).info
    if not info or len(info) < 5:
        raise RuntimeError("no info")
    keys = ["longName", "sector", "industry", "marketCap", "trailingPE", "forwardPE", "priceToBook",
            "returnOnEquity", "debtToEquity", "profitMargins", "revenueGrowth", "earningsGrowth",
            "trailingAnnualDividendYield"]
    return {k: info.get(k) for k in keys}


def safe_fundamentals(ticker):
    try:
        return get_fundamentals(ticker)
    except Exception:
        return {}


# ======================= LONG-TERM TAB =======================
def render_longterm(ticker, name):
    sym = currency(ticker)
    money = lambda x: f"{sym}{x:,.2f}"
    st.markdown("**Long-term means holding for 3 years or more.** Daily ups and downs matter less. "
                "What matters is whether the business is strong, fairly priced and the trend is healthy.")
    try:
        px, q = load_prices(ticker, 10)
    except Exception:
        st.error("Could not download long-term data. Check your connection and ticker, then press 'Refresh data'.")
        return
    if len(px) < 300:
        st.error("Less than 1.5 years of history found. Long-term analysis needs more data.")
        return
    close = px["Close"]
    ctx, _, _ = safe_context(10)
    nifty = ctx["nifty"].dropna() if (not ctx.empty and "nifty" in ctx) else None
    s = long_term_stats(close, nifty)
    f = safe_fundamentals(ticker)
    checks, ratio, n = long_term_checks(s, f)

    if ratio >= 0.5:
        dk, lt, em, word, tag = "#15803d", "#22c55e", "🟢", "ACCUMULATE", "Good for long-term investing"
        simple = ("**In simple words:** this looks like a solid long-term holding. Invest in small parts "
                  "(monthly or quarterly) instead of all at once.")
        box = st.success
    elif ratio >= 0.15:
        dk, lt, em, word, tag = "#b45309", "#f59e0b", "🟡", "HOLD / BUY ON DIPS", "Decent, but not a bargain"
        simple = ("**In simple words:** okay to hold if you own it. If you want to buy, do it slowly "
                  "and prefer price dips.")
        box = st.warning
    else:
        dk, lt, em, word, tag = "#b91c1c", "#ef4444", "🔴", "AVOID / WAIT", "Not attractive for long-term now"
        simple = ("**In simple words:** too many warning signs. Wait for the trend and business to improve "
                  "or look at other stocks.")
        box = st.error
    stars = int(min(5, max(1, round(1 + 4 * (ratio + 1) / 2)))) if n else 3
    title = f.get("longName") or ticker
    st.subheader("🌱 Long-term view")
    hero(dk, lt, em, word, tag,
         f"{title} &nbsp;|&nbsp; Price {money(s['price'])} &nbsp;|&nbsp; Data till {close.index[-1]:%d %b %Y}",
         f"Long-term quality: {'⭐' * stars}{'☆' * (5 - stars)} &nbsp;|&nbsp; {n} checks used"
         + ("" if f else " &nbsp;|&nbsp; Company fundamentals unavailable, price trend only"),
         (ratio + 1) / 2 * 100, labels=("AVOID", "HOLD", "ACCUMULATE"))
    box(simple)

    # key zones
    z_low = min(s["sma200"], s["sma50"])
    z_high = max(s["sma200"], s["sma50"]) if abs(s["sma50"] / s["sma200"] - 1) > 0.02 else s["sma200"] * 1.05
    review = s["sma200"] * 0.92
    if s["price"] > z_high * 1.10:
        zone_note = "Price is above this zone. Wait for a dip, or invest slowly in parts."
    elif s["price"] < z_low:
        zone_note = "Price is below this zone. Trend is weak, so go slowly."
    else:
        zone_note = "Price is near this zone. Buy in parts."
    k1, k2, k3 = st.columns(3)
    pcard(k1, "1️⃣ ACCUMULATE ZONE", f"{money(z_low)} to {money(z_high)}", zone_note, "#22c55e")
    pcard(k2, "2️⃣ REVIEW LEVEL", money(review),
          "If the price stays below this, the long-term trend has broken. Rethink your holding.", "#ef4444")
    if s["roll3"]:
        a, m, b = s["roll3"]
        pcard(k3, "3️⃣ WHAT HISTORY SAYS", f"{a * 100:+.0f}% to {b * 100:+.0f}%",
              f"Typical 3-year return of this stock in the past (middle half of cases, median {m * 100:+.0f}%). "
              "This is history, not a forecast.", "#3b82f6")
    else:
        pcard(k3, "3️⃣ WHAT HISTORY SAYS", "Not enough data", "Needs about 6+ years of history.", "#3b82f6")

    # performance row
    st.markdown("**Track record**")
    p1, p2, p3, p4, p5, p6 = st.columns(6)
    fmt = lambda x: "n/a" if x is None else f"{x * 100:+.1f}%"
    p1.metric("1-year growth", fmt(s["cagr1"]))
    p2.metric("3-year growth / yr", fmt(s["cagr3"]))
    p3.metric("5-year growth / yr", fmt(s["cagr5"]))
    p4.metric("Ups & downs (volatility)", f"{s['vol'] * 100:.0f}%", help="Yearly price swing. Lower = calmer.")
    p5.metric("Worst fall seen", f"{s['max_dd'] * 100:.0f}%", help="Biggest peak-to-bottom drop in this period")
    p6.metric("Below its high", f"{s['from_ath'] * 100:.0f}%")

    # checklist
    st.markdown("**Why this rating?**")
    cats = {}
    for ok, text, cat in checks:
        cats.setdefault(cat, []).append((ok, text))
    cols = st.columns(2)
    for i, (cat, items) in enumerate(cats.items()):
        with cols[i % 2]:
            st.markdown(f"*{cat}*")
            show_checks(items)
    st.caption("✅ good sign  |  ❌ warning sign  |  ➖ neutral")

    if f:
        cap = f.get("marketCap")
        cap_txt = "n/a" if not cap else (f"₹{cap / 1e7:,.0f} Cr" if sym == "₹" else f"${cap / 1e9:,.1f} B")
        dv = f.get("trailingAnnualDividendYield")
        de = f.get("debtToEquity")
        vals = [("Company size", cap_txt), ("P/E ratio", "n/a" if _num(f.get("trailingPE")) is None else f"{f['trailingPE']:.1f}"),
                ("P/B ratio", "n/a" if _num(f.get("priceToBook")) is None else f"{f['priceToBook']:.1f}"),
                ("Return on equity", "n/a" if _num(f.get("returnOnEquity")) is None else f"{f['returnOnEquity'] * 100:.0f}%"),
                ("Debt / equity", "n/a" if _num(de) is None else f"{de / 100:.2f}"),
                ("Profit margin", "n/a" if _num(f.get("profitMargins")) is None else f"{f['profitMargins'] * 100:.0f}%"),
                ("Dividend yield", "n/a" if _num(dv) is None else f"{dv * 100:.1f}%"),
                ("Sector", f.get("sector") or "n/a")]
        mc = st.columns(4)
        for i, (lab, val) in enumerate(vals):
            mc[i % 4].metric(lab, val)

    # charts
    st.markdown("**Price with long-term averages**")
    logy = st.checkbox("Log scale (fairer for long periods)", value=True, key="loglt")
    pl = pd.DataFrame({"Price": close, "50-day avg": close.rolling(50).mean(), "200-day avg": close.rolling(200).mean()})
    fig = go.Figure()
    for col, w in [("Price", 2), ("50-day avg", 1.2), ("200-day avg", 1.8)]:
        fig.add_trace(go.Scatter(x=pl.index, y=pl[col], name=col, line=dict(width=w)))
    fig.update_layout(height=420, margin=dict(t=10), yaxis_type="log" if logy else "linear", yaxis_title=f"Price ({sym})",
                      legend=dict(orientation="h", y=1.05))
    st.plotly_chart(fig, use_container_width=True)

    if nifty is not None and len(nifty) > 300:
        yrs = st.slider("Compare with Nifty 50 over (years)", 1, 10, 5, key="cmpyrs")
        start = close.index[-1] - pd.DateOffset(years=yrs)
        a = close[close.index >= start]
        b = nifty[nifty.index >= start].reindex(a.index).ffill()
        cmp = go.Figure()
        cmp.add_trace(go.Scatter(x=a.index, y=a / a.iloc[0] * 100, name=title, line=dict(width=3)))
        cmp.add_trace(go.Scatter(x=b.index, y=b / b.dropna().iloc[0] * 100, name="Nifty 50", line=dict(width=2)))
        cmp.update_layout(height=320, margin=dict(t=10), yaxis_title="Growth of 100",
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(cmp, use_container_width=True)

    # SIP calculator
    st.subheader("💰 SIP calculator: what if you had invested monthly?")
    sc1, sc2 = st.columns(2)
    amt = sc1.number_input(f"Monthly investment ({sym})", 500.0, 1e8, 5000.0, 500.0, key="sipamt")
    max_y = max(1, min(10, int((close.index[-1] - close.index[0]).days / 365.25)))
    syrs = sc2.slider("For how many past years?", 1, max_y, min(5, max_y), key="sipyrs")
    sip = sip_simulation(close, amt, syrs)
    if sip:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("You invested", money(sip["invested"]))
        r2.metric("Would be worth", money(sip["value"]))
        r3.metric("Total gain", f"{sip['gain'] * 100:+.0f}%")
        r4.metric("Approx. yearly return", f"{sip['annual'] * 100:+.1f}%")
        cv = sip["curve"]
        sf = go.Figure()
        sf.add_trace(go.Scatter(x=cv.index, y=cv["invested"], name="Money you put in", line=dict(width=2)))
        sf.add_trace(go.Scatter(x=cv.index, y=cv["value"], name="Value of holding", line=dict(width=3)))
        sf.update_layout(height=300, margin=dict(t=10), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(sf, use_container_width=True)
        st.caption("Uses the first trading day of each month. Past results do not guarantee future returns.")

    st.caption("Long-term investing still carries risk. Spread your money across several good companies. "
               "Not SEBI-registered investment advice.")


# ======================= SCANNER: DATA + LOGIC =======================
PAGE_ANALYZE = "📊 Analyze one stock"
PAGE_SCAN = "🔍 Scan & rank many stocks"

# Large, liquid NSE stocks (list changes over time; any symbol that fails is skipped and reported)
NIFTY50 = ["RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "BHARTIARTL", "ITC", "SBIN", "LT",
           "HINDUNILVR", "KOTAKBANK", "AXISBANK", "BAJFINANCE", "MARUTI", "SUNPHARMA", "M&M", "NTPC",
           "ULTRACEMCO", "TITAN", "ONGC", "POWERGRID", "ASIANPAINT", "WIPRO", "HCLTECH", "ADANIENT",
           "ADANIPORTS", "COALINDIA", "TATASTEEL", "JSWSTEEL", "BAJAJFINSV", "NESTLEIND", "TECHM",
           "GRASIM", "HINDALCO", "INDUSINDBK", "CIPLA", "DRREDDY", "EICHERMOT", "APOLLOHOSP", "BPCL",
           "TATACONSUM", "BRITANNIA", "HEROMOTOCO", "SBILIFE", "HDFCLIFE", "SHRIRAMFIN", "TRENT", "BEL"]


def to_symbol(s: str) -> str:
    s = s.strip().upper()
    return s if (not s or "." in s or s.startswith("^")) else s + ".NS"


def short_name(t: str) -> str:
    return t.replace(".NS", "").replace(".BO", "")


def _batch_download(tickers, **kw):
    for i in range(3):
        try:
            raw = yf.download(list(tickers), group_by="ticker", auto_adjust=True, progress=False,
                              threads=True, timeout=60, **kw)
            if raw is not None and not raw.empty:
                return raw
        except Exception:
            pass
        time.sleep(2 * (i + 1))
    return pd.DataFrame()


def _split_batch(raw, tickers):
    out = {}
    if raw is None or raw.empty:
        return out
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        for t in tickers:
            if t in lvl0:
                df = raw[t].dropna(how="all")
                if not df.empty:
                    out[t] = df
    elif len(tickers) == 1:
        out[tickers[0]] = raw
    return out


def _clean_ohlc(df, daily=False):
    df = df.copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize() if daily else idx
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Close"] > 0) & (df["High"] >= df["Low"])]
    if "Volume" not in df:
        df["Volume"] = 0
    df["Volume"] = df["Volume"].fillna(0)
    return df


def _pct(x):
    return np.nan if x is None else float(x) * 100


@st.cache_data(ttl=600, show_spinner="Scanning stocks, this can take about a minute...")
def scan_intraday(tickers: tuple, interval: str, thr: float, cost_pct: float):
    data = _split_batch(_batch_download(tickers, period="59d", interval=interval), tickers)
    if not data:
        raise RuntimeError("no data")  # failures are not cached
    rows, failed = [], []
    for t in tickers:
        try:
            df = _clean_ohlc(data[t])
            if len(df) < 300:
                raise ValueError("too short")
            d = intraday_features(df, interval)
            v = d.dropna(subset=["score"])
            plan = intraday_plan(v.iloc[-1], thr)
            last_day = d["day"].iloc[-1]
            prev_close = d.loc[d["day"] < last_day, "Close"].iloc[-1]
            tr, bs = intraday_backtest(d, thr, cost_pct / 100)
            row = {"Ticker": t, "Stock": short_name(t), "Price": plan["price"],
                   "Today (%)": (plan["price"] / prev_close - 1) * 100,
                   "Action": plan["action"], "Score": plan["score"],
                   "2-month move (%)": (d["Close"].iloc[-1] / d["Close"].iloc[0] - 1) * 100,
                   "Trades": 0, "Win rate (%)": np.nan, "Avg per trade (%)": np.nan,
                   "Backtest return (%)": np.nan, "Profit factor": np.nan, "Profitable": False}
            if bs:
                pf = min(bs["pf"], 99.0)
                row.update({"Trades": bs["n"], "Win rate (%)": bs["win"] * 100,
                            "Avg per trade (%)": bs["avg"] * 100, "Backtest return (%)": bs["total"] * 100,
                            "Profit factor": pf,
                            "Profitable": bool(bs["n"] >= 10 and bs["total"] > 0 and pf > 1.2)})
            rows.append(row)
        except Exception:
            failed.append(t)
    if not rows:
        raise RuntimeError("no rows")
    return pd.DataFrame(rows), failed


def _fund_one(t):
    try:
        info = yf.Ticker(t).info or {}
        keys = ["sector", "trailingPE", "returnOnEquity", "debtToEquity", "profitMargins",
                "revenueGrowth", "earningsGrowth"]
        return t, {k: info.get(k) for k in keys}
    except Exception:
        return t, {}


@st.cache_data(ttl=3600, show_spinner="Scanning stocks, this can take a minute or two...")
def scan_longterm(tickers: tuple, with_fund: bool):
    data = _split_batch(_batch_download(tickers, period="10y", interval="1d"), tickers)
    if not data:
        raise RuntimeError("no data")
    ctx, _, _ = safe_context(10)
    nifty = ctx["nifty"].dropna() if (not ctx.empty and "nifty" in ctx) else None
    funds = {}
    if with_fund:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as ex:
            for t, f in ex.map(_fund_one, list(data.keys())):
                funds[t] = f
    rows, failed = [], []
    for t in tickers:
        try:
            close = _clean_ohlc(data[t], daily=True)["Close"]
            if len(close) < 300:
                raise ValueError("too short")
            s = long_term_stats(close, nifty)
            checks, ratio, n = long_term_checks(s, funds.get(t, {}))
            rating = "ACCUMULATE" if ratio >= 0.5 else "HOLD" if ratio >= 0.15 else "AVOID"
            grown = None
            if len(close) > 1261:
                grown = 100000 * close.iloc[-1] / close.iloc[-1261]
            rows.append({"Ticker": t, "Stock": short_name(t), "Price": s["price"], "Rating": rating,
                         "Score": (ratio + 1) / 2 * 100, "1-year (%)": _pct(s["cagr1"]),
                         "3-year / yr (%)": _pct(s["cagr3"]), "5-year / yr (%)": _pct(s["cagr5"]),
                         "1 lakh grew to": np.nan if grown is None else grown,
                         "Worst fall (%)": s["max_dd"] * 100, "Below high (%)": s["from_ath"] * 100,
                         "Above 200-day avg": "Yes" if s["price"] > s["sma200"] else "No",
                         "Beat Nifty (1y)": ("Yes" if s["rel1"] > 0 else "No") if s["rel1"] is not None else "n/a",
                         "Past 1-yr hit rate (%)": float((close.pct_change(252).dropna() > 0).mean() * 100),
                         "Past median 1-yr (%)": float(close.pct_change(252).dropna().median() * 100)})
        except Exception:
            failed.append(t)
    if not rows:
        raise RuntimeError("no rows")
    return pd.DataFrame(rows), failed


# ======================= PRICE RANGE FILTER =======================
EXTRA_NSE = ["AMBUJACEM", "BANKBARODA", "BOSCHLTD", "CANBK", "CHOLAFIN", "COLPAL", "DABUR", "DLF", "DIVISLAB",
             "GAIL", "GODREJCP", "HAVELLS", "ICICIPRULI", "IOC", "INDIGO", "IRCTC", "IRFC", "JINDALSTEL", "LICI",
             "LODHA", "MARICO", "MOTHERSON", "NAUKRI", "PFC", "PIDILITIND", "PNB", "RECLTD", "SBICARD", "SHREECEM",
             "SIEMENS", "SRF", "TORNTPHARM", "TVSMOTOR", "UNITDSPR", "VEDL", "ZYDUSLIFE", "HAL", "BHARATFORG",
             "ADANIGREEN", "ADANIPOWER", "ATGL", "DMART", "ETERNAL", "JIOFIN", "NHPC", "SJVN", "IDFCFIRSTB",
             "YESBANK", "FEDERALBNK", "BANDHANBNK", "AUBANK", "PETRONET", "IDEA", "SUZLON", "BHEL", "NMDC", "SAIL",
             "IEX", "TATAPOWER", "TATAELXSI", "TATACOMM", "LTIM", "MPHASIS", "PERSISTENT", "COFORGE", "POLYCAB",
             "CUMMINSIND", "ASHOKLEY", "BALKRISIND", "BERGEPAINT", "VOLTAS", "CROMPTON", "DIXON", "ASTRAL",
             "SUPREMEIND", "APLAPOLLO", "JSWENERGY", "RVNL", "IRB", "NBCC", "HUDCO", "IOB", "UCOBANK",
             "CENTRALBK", "BANKINDIA", "IDBI", "DELHIVERY", "NATIONALUM", "HINDCOPPER", "GRANULES", "AUROPHARMA",
             "LUPIN", "BIOCON", "ALKEM", "MANKIND", "MAXHEALTH", "FORTIS", "LAURUSLABS", "GLENMARK", "CONCOR",
             "GODREJPROP", "OBEROIRLTY", "PRESTIGE", "PHOENIXLTD", "MUTHOOTFIN", "MANAPPURAM", "LICHSGFIN",
             "M&MFIN", "BAJAJ-AUTO", "HINDPETRO", "OIL", "MGL", "IGL", "GUJGASLTD", "PAYTM", "NYKAA", "POLICYBZR",
             "ZEEL", "RPOWER", "JPPOWER", "NCC", "KPITTECH", "CDSL", "BSE", "ANGELONE", "ABCAPITAL", "PEL",
             "RBLBANK", "KARURVYSYA", "CUB", "SOUTHBANK", "TATACHEM", "UPL", "PIIND", "DEEPAKNTR", "NAVINFLUOR",
             "AARTIIND", "ESCORTS", "EXIDEIND", "AMARAJABAT", "APOLLOTYRE", "CEATLTD", "MRF", "PAGEIND"]
WIDE_LIST = list(dict.fromkeys(NIFTY50 + EXTRA_NSE))

MAX_SCAN = 60
PRICE_PRESETS = {
    "Any price (no filter)": None,
    "Under ₹100": (0, 100),
    "₹100 to ₹500": (100, 500),
    "₹500 to ₹1,000": (500, 1000),
    "₹1,000 to ₹3,000": (1000, 3000),
    "₹3,000 to ₹10,000": (3000, 10000),
    "Above ₹10,000": (10000, 1e12),
    "Custom range": "custom",
}


@st.cache_data(ttl=600, show_spinner="Checking current prices of all stocks...")
def fetch_last_prices(tickers: tuple):
    data = _split_batch(_batch_download(tickers, period="10d", interval="1d"), tickers)
    if not data:
        raise RuntimeError("no data")
    rows = []
    for t, df in data.items():
        try:
            df = _clean_ohlc(df, daily=True)
            rows.append({"Ticker": t, "Stock": short_name(t), "Price": float(df["Close"].iloc[-1]),
                         "Turnover": float((df["Close"] * df["Volume"]).tail(5).mean())})
        except Exception:
            pass
    if not rows:
        raise RuntimeError("no rows")
    return pd.DataFrame(rows)


def _rl():
    return st.session_state.get("range_label", "")


def apply_price_range(tickers):
    """Shows the price-range picker. Returns the (possibly filtered) tickers, or None to stop."""
    st.markdown("**💰 Price range**")
    c1, c2, c3 = st.columns([2, 1, 1])
    preset = c1.selectbox("Search only stocks priced", list(PRICE_PRESETS.keys()), key="s_price_preset",
                          help="Uses each stock's latest closing price")
    rng = PRICE_PRESETS[preset]
    if rng == "custom":
        lo = c2.number_input("From (₹)", 0.0, 1e7, 100.0, 50.0, key="s_price_lo")
        hi = c3.number_input("To (₹)", 0.0, 1e7, 1000.0, 50.0, key="s_price_hi")
        if hi < lo:
            st.warning("'To' price must be higher than 'From' price.")
            return None
    elif rng is None:
        if len(tickers) <= MAX_SCAN:
            st.session_state["range_label"] = ""
            return tickers
        lo, hi = 0.0, 1e12  # no price filter, but keep the scan fast
    else:
        lo, hi = rng

    try:
        pr = fetch_last_prices(tickers)
    except Exception:
        st.error("Could not check prices. Check your connection and press 'Refresh data' in the sidebar.")
        return None
    sel = pr[(pr["Price"] >= lo) & (pr["Price"] <= hi)].sort_values("Turnover", ascending=False)
    hi_txt = "no upper limit" if hi >= 1e11 else f"₹{hi:,.0f}"
    if rng is None:
        st.session_state["range_label"] = ""
    else:
        st.session_state["range_label"] = f" (priced ₹{lo:,.0f} to {hi_txt})" if hi < 1e11 else f" (priced above ₹{lo:,.0f})"
    if sel.empty:
        st.warning("No stock in this list is priced in that range. Try another range or the wider NSE list.")
        return None
    note = (f"{len(sel)} stocks in this list." if rng is None
            else f"Found **{len(sel)}** stocks priced between ₹{lo:,.0f} and {hi_txt}.")
    if len(sel) > MAX_SCAN:
        note += f" Scanning the {MAX_SCAN} most actively traded ones to keep it fast."
        sel = sel.head(MAX_SCAN)
    st.info(note)
    with st.expander("See the stocks in this price range"):
        st.dataframe(sel[["Stock", "Price"]], hide_index=True, use_container_width=True,
                     column_config={"Price": st.column_config.NumberColumn(format="%.2f")})
    return tuple(sel["Ticker"])


# ======================= SCANNER PAGE =======================
def _go_analyze(sel_key):
    st.session_state["ticker_in"] = st.session_state[sel_key]
    st.session_state["page_sel"] = PAGE_ANALYZE


def _analyze_jump(df, key):
    if df.empty:
        return
    c1, c2 = st.columns([3, 1])
    c1.selectbox("Open a stock in the detailed analysis", df["Ticker"].tolist(), key=key,
                 format_func=short_name)
    c2.write("")
    c2.write("")
    c2.button("Analyze this stock →", key=key + "_btn", on_click=_go_analyze, args=(key,))


def _pick_cards(df, kind):
    cols = st.columns(3)
    for i, (_, r) in enumerate(df.head(3).iterrows()):
        if kind == "intraday":
            color = "#22c55e" if r["Action"] == "BUY" else "#ef4444"
            pcard(cols[i], ("🥇 BEST PICK" if i == 0 else f"🏆 PICK #{i + 1}"), f"{r['Stock']}: {r['Action']}",
                  f"Price {r['Price']:,.2f} | Signal {r['Score']:+.1f} | Past win rate {r['Win rate (%)']:.0f}% | "
                  f"Past return {r['Backtest return (%)']:+.1f}%", color)
        else:
            pcard(cols[i], ("🥇 BEST PICK" if i == 0 else f"🏆 PICK #{i + 1}"), f"{r['Stock']}: {r['Rating']}",
                  f"Score {r['Score']:.0f}/100 | 3-yr growth {r['3-year / yr (%)']:+.0f}% per year | "
                  f"Worst fall {r['Worst fall (%)']:.0f}%", "#22c55e")


def render_scanner():
    st.title("🔍 Scan & rank many stocks")
    st.caption("Checks many stocks at once and ranks them. Free Yahoo Finance data. "
               "Educational only, not SEBI-registered investment advice.")

    u1, u2 = st.columns([1, 2])
    universe = u1.radio("Which stocks?", ["Nifty 50 (large companies)", "Wider NSE list (~190 stocks, all price ranges)", "My own list"], key="uni")
    if universe.startswith("Nifty"):
        tickers = tuple(to_symbol(x) for x in NIFTY50)
        u2.info(f"{len(tickers)} large NSE companies. The list can change over time, and any symbol that "
                "fails to load is skipped and shown below the table.")
    elif universe.startswith("Wider"):
        tickers = tuple(to_symbol(x) for x in WIDE_LIST)
        u2.info(f"{len(tickers)} NSE stocks from large to small prices. The list can change over time, and any "
                "symbol that fails to load is skipped.")
    else:
        txt = u2.text_area("Type stock symbols separated by commas (NSE symbols work without .NS)",
                           "RELIANCE, TCS, INFY, HDFCBANK, ITC, SBIN, LT, TATASTEEL", key="custom_list")
        tickers = tuple(dict.fromkeys(to_symbol(x) for x in txt.replace("\n", ",").split(",") if x.strip()))[:60]
        u2.caption(f"{len(tickers)} stocks selected (maximum 60).")
    if not tickers:
        st.warning("Add at least one stock symbol.")
        return

    tickers = apply_price_range(tickers)
    if tickers is None:
        return

    horizon = st.radio("📅 Pick a time frame", ["Today", "Tomorrow", "This week", "This month", "This year"],
                       horizontal=True, key="s_horizon")
    HOR = {"Tomorrow": 1, "This week": 5, "This month": 21}
    st.caption({"Today": "Same-day trades: buy and sell before the market closes.",
                "Tomorrow": "Which stocks are more likely to close higher tomorrow.",
                "This week": "Which stocks are more likely to be higher in about 5 trading days.",
                "This month": "Which stocks are more likely to be higher in about 21 trading days.",
                "This year": "Which stocks look best for the coming year and beyond."}[horizon])

    # ---------------- Intraday ----------------
    if horizon == "Today":
        st.markdown("Finds stocks where the intraday method **made money over the last ~2 months** and "
                    "shows which ones have a **BUY or SELL signal right now**.")
        a, b, c = st.columns(3)
        interval = a.selectbox("Candle size", ["15m", "5m"], key="s_iv")
        thr = b.slider("Signal strictness", 2.5, 4.5, 3.0, 0.5, key="s_thr")
        cost = c.number_input("Round-trip cost (%)", 0.0, 1.0, 0.06, 0.01, key="s_cost")
        if st.button("🔍 Scan intraday now", type="primary", key="go_i"):
            st.session_state["scan_i"] = True
        if st.session_state.get("scan_i"):
            try:
                df, failed = scan_intraday(tickers, interval, float(thr), float(cost))
            except Exception:
                st.error("Could not download data for these stocks. Check your connection and press "
                         "'Refresh data' in the sidebar, then scan again.")
                df = None
            if df is not None:
                df = df.copy()
                df["_pick"] = df["Profitable"] & (df["Action"] != "WAIT")
                sort_by = st.radio("Rank by", ["Best picks (profitable + signal now)", "Most profitable history",
                                               "Strongest signal now", "Today's biggest movers"],
                                   horizontal=True, key="s_sort_i")
                only_p = st.checkbox("Show only stocks that were profitable", value=False, key="s_only_i")
                if only_p:
                    df = df[df["Profitable"]]
                if sort_by.startswith("Best"):
                    df = df.sort_values(["_pick", "Backtest return (%)"], ascending=[False, False], na_position="last")
                elif sort_by.startswith("Most"):
                    df = df.sort_values("Backtest return (%)", ascending=False, na_position="last")
                elif sort_by.startswith("Strongest"):
                    df = df.assign(_abs=df["Score"].abs()).sort_values("_abs", ascending=False)
                else:
                    df = df.assign(_abs=df["Today (%)"].abs()).sort_values("_abs", ascending=False)

                picks = df[df["_pick"]].sort_values("Backtest return (%)", ascending=False)
                st.subheader(f"🏆 Top picks right now{_rl()}")
                if picks.empty:
                    st.warning("No stock has both a profitable history and a clear signal right now. "
                               "Waiting is a valid choice. Scan again after the next candles.")
                else:
                    _pick_cards(picks, "intraday")
                    st.caption("A pick = the method made money on this stock in the past AND there is a "
                               "BUY / SELL (SHORT) signal now. Always use the stop-loss from the detailed analysis.")

                def verdict(r):
                    if r["Trades"] < 10:
                        return "⚠️ Too few trades"
                    return "✅ Profitable" if r["Profitable"] else "❌ Lost / weak"

                show = df.copy()
                show["Signal now"] = show["Action"].map({"BUY": "🟢 BUY", "WAIT": "🟡 WAIT", "SELL (SHORT)": "🔴 SELL (SHORT)"})
                show["Past result"] = show.apply(verdict, axis=1)
                show = show[["Stock", "Price", "Today (%)", "Signal now", "Score", "Past result", "Trades",
                             "Win rate (%)", "Avg per trade (%)", "Backtest return (%)", "Profit factor",
                             "2-month move (%)", "Ticker"]]
                st.subheader("All stocks")
                st.dataframe(show.drop(columns=["Ticker"]), hide_index=True, use_container_width=True,
                             column_config={
                                 "Price": st.column_config.NumberColumn(format="%.2f"),
                                 "Today (%)": st.column_config.NumberColumn(format="%.2f"),
                                 "Score": st.column_config.NumberColumn(format="%.1f", help="Signal strength. +3 or more = BUY, -3 or less = SELL (SHORT)"),
                                 "Win rate (%)": st.column_config.NumberColumn(format="%.0f"),
                                 "Avg per trade (%)": st.column_config.NumberColumn(format="%.2f"),
                                 "Backtest return (%)": st.column_config.NumberColumn(format="%.1f", help="Total return of the method over ~2 months after costs"),
                                 "Profit factor": st.column_config.NumberColumn(format="%.2f", help="Total profit divided by total loss. Above 1.2 is decent."),
                                 "2-month move (%)": st.column_config.NumberColumn(format="%.1f", help="How much the stock price itself moved"),
                             })
                if failed:
                    st.caption("Skipped (could not load): " + ", ".join(short_name(x) for x in failed))
                _analyze_jump(df, "jump_i")
                st.caption("Past results use only about 2 months of Yahoo intraday data, so they are a small sample "
                           "and do not guarantee future profit.")

    # ---------------- Long-term ----------------
    elif horizon == "This year":
        st.markdown("Ranks stocks for **this year and the years beyond** using growth, trend, risk and (optionally) company quality.")
        with_f = st.checkbox("Include company quality (profit, debt, valuation). Slower, and Yahoo may not "
                             "return it for every stock.", value=False, key="s_fund")
        if st.button("🔍 Scan long-term now", type="primary", key="go_l"):
            st.session_state["scan_l"] = True
        if st.session_state.get("scan_l"):
            try:
                dl, failed_l = scan_longterm(tickers, bool(with_f))
            except Exception:
                st.error("Could not download data for these stocks. Check your connection and press "
                         "'Refresh data' in the sidebar, then scan again.")
                dl = None
            if dl is not None:
                dl = dl.copy()
                f1, f2 = st.columns(2)
                sort_l = f1.selectbox("Rank by", ["Best overall score", "Highest 5-year growth", "Highest 3-year growth",
                                                  "Lowest risk (smallest worst fall)", "Closest to its high"],
                                      key="s_sort_l")
                show_f = f2.selectbox("Show", ["All stocks", "Only ACCUMULATE", "Only stocks that beat Nifty (1y)",
                                               "Only stocks above 200-day average"], key="s_show_l")
                if show_f == "Only ACCUMULATE":
                    dl = dl[dl["Rating"] == "ACCUMULATE"]
                elif show_f.startswith("Only stocks that beat"):
                    dl = dl[dl["Beat Nifty (1y)"] == "Yes"]
                elif show_f.startswith("Only stocks above"):
                    dl = dl[dl["Above 200-day avg"] == "Yes"]
                order = {"Best overall score": ("Score", False), "Highest 5-year growth": ("5-year / yr (%)", False),
                         "Highest 3-year growth": ("3-year / yr (%)", False),
                         "Lowest risk (smallest worst fall)": ("Worst fall (%)", False),
                         "Closest to its high": ("Below high (%)", False)}[sort_l]
                dl = dl.sort_values(order[0], ascending=order[1], na_position="last")

                st.subheader(f"🏆 Top long-term picks{_rl()}")
                top = dl[dl["Rating"] == "ACCUMULATE"].sort_values("Score", ascending=False)
                if top.empty:
                    st.warning("No stock earned an ACCUMULATE rating in this list right now. "
                               "Check the HOLD stocks below, or turn on company quality for a fuller picture.")
                else:
                    _pick_cards(top, "long")

                sym = "₹"
                show = dl.copy()
                show["Rating"] = show["Rating"].map({"ACCUMULATE": "🟢 ACCUMULATE", "HOLD": "🟡 HOLD", "AVOID": "🔴 AVOID"})
                show["1 lakh grew to"] = show["1 lakh grew to"].map(lambda x: "n/a" if pd.isna(x) else f"{sym}{x:,.0f}")
                st.subheader("All stocks")
                st.dataframe(show[["Stock", "Price", "Rating", "Score", "1-year (%)", "3-year / yr (%)",
                                   "5-year / yr (%)", "1 lakh grew to", "Worst fall (%)", "Below high (%)",
                                   "Above 200-day avg", "Beat Nifty (1y)", "Past 1-yr hit rate (%)", "Past median 1-yr (%)"]],
                             hide_index=True, use_container_width=True,
                             column_config={
                                 "Price": st.column_config.NumberColumn(format="%.2f"),
                                 "Score": st.column_config.NumberColumn(format="%.0f", help="0 to 100. Higher is better."),
                                 "1-year (%)": st.column_config.NumberColumn(format="%.1f"),
                                 "3-year / yr (%)": st.column_config.NumberColumn(format="%.1f"),
                                 "5-year / yr (%)": st.column_config.NumberColumn(format="%.1f"),
                                 "1 lakh grew to": st.column_config.TextColumn(help="What ₹1,00,000 invested 5 years ago is worth now"),
                                 "Worst fall (%)": st.column_config.NumberColumn(format="%.0f", help="Biggest peak-to-bottom drop"),
                                 "Below high (%)": st.column_config.NumberColumn(format="%.0f"),
                                 "Past 1-yr hit rate (%)": st.column_config.NumberColumn(format="%.0f", help="How often this stock was higher after any 1-year period in the past"),
                                 "Past median 1-yr (%)": st.column_config.NumberColumn(format="%.0f", help="Typical 1-year return in the past"),
                             })
                if failed_l:
                    st.caption("Skipped (could not load): " + ", ".join(short_name(x) for x in failed_l))
                if not with_f:
                    st.caption("Ratings here use price trend and growth only. Turn on company quality for profit, debt and valuation checks.")
                _analyze_jump(dl, "jump_l")
                st.caption("Past growth does not guarantee future returns. Spread money across several good companies.")

    else:
        _render_horizon_scan(tickers, horizon, HOR[horizon])


# ======================= HORIZON SCANNER (TOMORROW / WEEK / MONTH) =======================
@st.cache_data(ttl=1800, show_spinner="Scanning stocks and training models, this can take a few minutes...")
def scan_horizon(tickers: tuple, h: int):
    """For each stock: chance that the close is higher h trading days from now."""
    data = _split_batch(_batch_download(tickers, period="5y", interval="1d"), tickers)
    if not data:
        raise RuntimeError("no data")
    ctx, _, _ = safe_context(5)
    rows, failed = [], []
    for t in tickers:
        try:
            px = _clean_ohlc(data[t], daily=True)
            if len(px) < 400:
                raise ValueError("too short")
            d = build_features(px, ctx)
            d["target"] = (d["Close"].shift(-h) > d["Close"]).astype(int)
            feats = feature_list(d)
            alld = d.dropna(subset=feats)
            hist = alld.iloc[:-h]  # last h rows have no known outcome yet
            split = int(len(hist) * 0.8)
            train, test = hist.iloc[:max(split - h, 50)], hist.iloc[split:]  # gap avoids overlap leakage
            ms = make_models()
            for m in ms:
                m.fit(train[feats].values, train["target"].values)
            p_test = ensemble_proba(ms, test[feats].values)
            acc = accuracy_score(test["target"].values, (p_test >= 0.5).astype(int))
            base = max(test["target"].mean(), 1 - test["target"].mean())
            final = make_models()
            for m in final:
                m.fit(hist[feats].values, hist["target"].values)
            last = alld.iloc[-1]
            prob_up = float(ensemble_proba(final, alld[feats].iloc[[-1]].values)[0])
            beats = bool(acc > base + 0.015)
            plan = trade_plan(last, prob_up, beats, 0.0)
            price = float(last["Close"])
            move = float(last["atr_pct"]) * np.sqrt(h)  # typical move over h days
            if beats and prob_up >= 0.55:
                outlook = "LIKELY UP"
            elif beats and prob_up <= 0.45:
                outlook = "LIKELY DOWN"
            else:
                outlook = "UNCLEAR"
            c = px["Close"]
            rows.append({"Ticker": t, "Stock": short_name(t), "Price": price, "Outlook": outlook,
                         "Chance of rising (%)": prob_up * 100, "Beats guessing": "Yes" if beats else "No",
                         "Model accuracy (%)": acc * 100, "Guess baseline (%)": base * 100,
                         "Past hit rate (%)": float((c.shift(-h) > c).dropna().mean() * 100),
                         "Past median move (%)": float(c.pct_change(h).median() * 100),
                         "Typical move (+/- %)": move * 100,
                         "Plan": plan["action"], "Plan score": plan["score"],
                         "Stop-loss": price - 1.5 * move * price, "Target 1": price + 2 * move * price,
                         "Target 2": price + 3 * move * price})
        except Exception:
            failed.append(t)
    if not rows:
        raise RuntimeError("no rows")
    return pd.DataFrame(rows), failed


def _render_horizon_scan(tickers, label, h):
    question = {1: "close **higher tomorrow** than today's close",
                5: "be **higher 5 trading days from now** (about one week)",
                21: "be **higher 21 trading days from now** (about one month)"}[h]
    st.markdown(f"For every stock, a model learns from 5 years of prices and market data and estimates the chance "
                f"it will {question}. Stocks are then ranked. The model is tested on days it had never seen, and a "
                "stock only gets LIKELY UP / LIKELY DOWN if the model **beats plain guessing** on that stock.")
    if st.button(f"🔍 Scan for {label.lower()} now", type="primary", key=f"go_h{h}"):
        st.session_state[f"scan_h{h}"] = True
    if not st.session_state.get(f"scan_h{h}"):
        return
    try:
        df, failed = scan_horizon(tickers, h)
    except Exception:
        st.error("Could not download data for these stocks. Check your connection and press "
                 "'Refresh data' in the sidebar, then scan again.")
        return
    df = df.copy()
    sort_by = st.radio("Rank by", ["Best picks (likely up)", "Highest chance of rising",
                                   "Most likely to fall (to avoid)", "Biggest typical move"],
                       horizontal=True, key=f"s_sort_h{h}")
    show_f = st.selectbox("Show", ["All stocks", "Only LIKELY UP", "Only LIKELY DOWN"], key=f"s_show_h{h}")
    if show_f == "Only LIKELY UP":
        df = df[df["Outlook"] == "LIKELY UP"]
    elif show_f == "Only LIKELY DOWN":
        df = df[df["Outlook"] == "LIKELY DOWN"]
    if sort_by.startswith("Best"):
        df = df.assign(_k=(df["Outlook"] == "LIKELY UP").astype(int)).sort_values(
            ["_k", "Chance of rising (%)"], ascending=[False, False])
    elif sort_by.startswith("Highest"):
        df = df.sort_values("Chance of rising (%)", ascending=False)
    elif sort_by.startswith("Most likely"):
        df = df.sort_values("Chance of rising (%)", ascending=True)
    else:
        df = df.sort_values("Typical move (+/- %)", ascending=False)

    st.subheader(f"🏆 Top picks for {label.lower()}{_rl()}")
    picks = df[df["Outlook"] == "LIKELY UP"].sort_values("Chance of rising (%)", ascending=False)
    if picks.empty:
        st.warning("No stock has a trustworthy 'likely up' reading right now. Waiting is a valid choice.")
    else:
        cols = st.columns(3)
        for i, (_, r) in enumerate(picks.head(3).iterrows()):
            pcard(cols[i], ("🥇 BEST PICK" if i == 0 else f"🏆 PICK #{i + 1}"), f"{r['Stock']}: {r['Chance of rising (%)']:.0f}% chance up",
                  f"Price ₹{r['Price']:,.2f} | Stop-loss ₹{r['Stop-loss']:,.2f} | Target ₹{r['Target 1']:,.2f} | "
                  f"Past accuracy {r['Model accuracy (%)']:.0f}% vs guessing {r['Guess baseline (%)']:.0f}%", "#22c55e")

    show = df.copy()
    show["Outlook"] = show["Outlook"].map({"LIKELY UP": "🟢 LIKELY UP", "LIKELY DOWN": "🔴 LIKELY DOWN",
                                           "UNCLEAR": "🟡 UNCLEAR"})
    show["Plan"] = show["Plan"].map({"BUY": "🟢 BUY", "WAIT": "🟡 WAIT", "SELL / AVOID": "🔴 SELL / AVOID"})
    st.subheader("All stocks")
    st.dataframe(show[["Stock", "Price", "Outlook", "Chance of rising (%)", "Beats guessing", "Model accuracy (%)",
                       "Guess baseline (%)", "Past hit rate (%)", "Typical move (+/- %)", "Plan", "Stop-loss",
                       "Target 1", "Target 2"]],
                 hide_index=True, use_container_width=True,
                 column_config={
                     "Price": st.column_config.NumberColumn(format="%.2f"),
                     "Chance of rising (%)": st.column_config.NumberColumn(format="%.0f", help="Model's estimate. 50 means no idea."),
                     "Model accuracy (%)": st.column_config.NumberColumn(format="%.0f", help="How often the model was right on days it had not seen"),
                     "Guess baseline (%)": st.column_config.NumberColumn(format="%.0f", help="Accuracy of always guessing the more common direction"),
                     "Past hit rate (%)": st.column_config.NumberColumn(format="%.0f", help="How often this stock rose over this period in the past"),
                     "Typical move (+/- %)": st.column_config.NumberColumn(format="%.1f", help="Usual size of the price swing over this period"),
                     "Stop-loss": st.column_config.NumberColumn(format="%.2f"),
                     "Target 1": st.column_config.NumberColumn(format="%.2f"),
                     "Target 2": st.column_config.NumberColumn(format="%.2f"),
                 })
    if failed:
        st.caption("Skipped (could not load): " + ", ".join(short_name(x) for x in failed))
    _analyze_jump(df, f"jump_h{h}")
    st.caption("Predicting prices is hard: a model that is right 55% of the time is already good. "
               "Always use a stop-loss. Not SEBI-registered investment advice.")


# ======================= MAIN LAYOUT =======================
ui_html(CSS)

with st.sidebar:
    page = st.radio("Page", [PAGE_ANALYZE, PAGE_SCAN], key="page_sel")
    st.divider()
    ticker = st.text_input("Ticker (for detailed analysis)", "RELIANCE.NS", key="ticker_in").strip().upper()
    name = st.text_input("Company name for news", ticker.split(".")[0])
    years = st.slider("History for Short-term tab (years)", 2, 10, 5)
    cost_pct = st.number_input("Short-term round-trip cost (%)", 0.0, 2.0, 0.20, 0.05,
                               help="Brokerage + STT + taxes/charges for buy and sell together")
    if st.button("Refresh data", type="primary"):
        st.cache_data.clear()
        st.rerun()
    st.caption("Examples: TCS.NS, INFY.NS, HDFCBANK.NS, 500325.BO, ^NSEI (Nifty 50)")

if page == PAGE_SCAN:
    try:
        render_scanner()
    except Exception as e:
        st.error(f"Something went wrong on this page: {e}")
else:
    st.title("📈 Stock Analysis Dashboard v9")
    st.caption("Free data: Yahoo Finance + Google News. Educational only, not financial advice.")
    tab_i, tab_s, tab_l = st.tabs(["⚡ Intraday (same day)", "📅 Short-term (1-5 days)", "🌱 Long-term (3+ years)"])
    for tab, fn, args in [(tab_i, render_intraday, (ticker, name)),
                          (tab_s, render_swing, (ticker, years, name, cost_pct)),
                          (tab_l, render_longterm, (ticker, name))]:
        with tab:
            try:
                fn(*args)
            except Exception as e:
                st.error(f"Something went wrong in this section: {e}")