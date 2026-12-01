"""
Stock Analysis Dashboard v5: attractive Buy/Sell plan + backtest

Setup:
    python -m pip install --upgrade streamlit yfinance pandas numpy scikit-learn plotly feedparser vaderSentiment
Run:
    python -m streamlit run stock_dashboard_v5.py

Tickers: NSE -> RELIANCE.NS | BSE -> 500325.BO | US -> AAPL
Best used AFTER market close (3:30 PM IST) so the last candle is complete.
Educational only. Not SEBI-registered investment advice.
"""
import time
import urllib.parse
from datetime import datetime, timezone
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

st.set_page_config(page_title="Stock Analysis Dashboard v5", layout="wide")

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


# ======================= UI =======================
st.title("📈 Stock Analysis Dashboard v5")
st.caption("Free data: Yahoo Finance + Google News. Educational only, not financial advice.")

with st.sidebar:
    ticker = st.text_input("Ticker", "RELIANCE.NS").strip().upper()
    years = st.slider("History (years)", 2, 10, 5)
    name = st.text_input("Company name for news", ticker.split(".")[0])
    cost_pct = st.number_input("Round-trip trading cost (%)", 0.0, 2.0, 0.20, 0.05,
                               help="Brokerage + STT + taxes/charges for buy and sell together")
    if st.button("Refresh data", type="primary"):
        st.cache_data.clear()
        st.rerun()

try:
    px_df, q = load_prices(ticker, years)
except Exception:
    st.error("Could not download data for this ticker and no saved copy exists. "
             "Check your internet connection / VPN and the ticker (NSE needs .NS, BSE needs .BO), "
             "then press 'Refresh data'.")
    st.stop()

if len(px_df) < 250:
    st.error(f"Only {len(px_df)} days of data found. Need at least 250. Try a longer history or another ticker.")
    st.stop()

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
    st.stop()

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
