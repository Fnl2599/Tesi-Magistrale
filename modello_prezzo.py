import os
import sys
import glob
import json
import time
import shutil
import logging
import warnings
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from scipy import stats
from tqdm import tqdm

CONFIG = {
    "cartella_dati": "dati",
    "file_prezzi": "S&P 500.csv",
    "file_fnspid": "news_clean.csv",
    "file_kaggle": "sp500_headlines_2008_2024.csv",
    "file_punteggi": {"filtrate": "sentiment_scored_filtrato.csv",
                      "non_filtrate": "sentiment_scored.csv"},
    "notizie": "filtrate",

    "data_inizio": "2010-01-01",
    "data_fine": "2023-12-31",
    "train_size": 2706,
    "validation_size": 503,

    "seed": 42,
    "seed_ottimizzazione": 42,

    "time_steps": 30,
    "finestra_standardizzazione": 30,

    "garch_frequenza_selezione": "6ME",
    "garch_finestra_giorni": 504,
    "garch_min_osservazioni": 120,

    "finbert_modello": "ProsusAI/finbert",
    "finbert_batch": 16,
    "soglia_negative": -0.5,
    "finestre_notizie": [1, 2, 3],

    "n_trials_rete": 50,
    "n_trials_lgbm": 100,
    "oof_blocchi": 4,
    "oof_quota_iniziale": 0.4,

    "blocco_bootstrap": 10,
    "n_bootstrap": 5000,

    "cartella_risultati": "risultati_prezzo",
    "riusa_risultati": True,
}

CARTELLA_CHECKPOINT = os.path.join(CONFIG["cartella_risultati"], "checkpoint")
CARTELLA_MODO = os.path.join(CONFIG["cartella_risultati"], f"notizie_{CONFIG['notizie']}")
for c in (CARTELLA_CHECKPOINT, CARTELLA_MODO):
    os.makedirs(c, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler(os.path.join(CARTELLA_MODO, "log.txt"), encoding="utf-8")])
log = logging.getLogger("prezzo")
warnings.filterwarnings("ignore")

import torch
import torch.nn.functional as F
import lightgbm as lgb
import optuna
import talib as ta
import tensorflow as tf
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dense, Dropout
from sklearn.metrics import mean_squared_error

optuna.logging.set_verbosity(optuna.logging.WARNING)
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VERSIONI = [("completo", True), ("senza_sentiment", False)]
GARCH_COLS = ["garch_cond_vol", "garch_std_resid", "garch_persistence", "garch_leverage", "garch_model_type"]
SENT_COLS = ["sentiment_score", "n_articles", "sentiment_std", "neg_share"]
CAT_IDX = [1 + GARCH_COLS.index("garch_model_type")]
FEATURES = ["Ultimo", "Apertura", "Massimo", "Minimo", "RSI5", "RSI20", "macd", "macdhist",
            "slowk", "slowd", "WR5", "WR20", "ROC5", "ROC20", "CCI5", "CCI20",
            "NATR5", "NATR20", "TRANGE", "ADX14"]
SPECIFICAZIONI_GARCH = (
    [("ARCH_1", "ARCH", 1, 0, False, False)]
    + [(f"GARCH_{p}{q}", "GARCH", p, q, False, False) for p in (1, 2, 3) for q in (1, 2, 3)]
    + [(f"EGARCH_{p}{q}", "EGARCH", p, q, False, False) for p in (1, 2, 3) for q in (1, 2, 3)]
    + [(f"GJR_{p}{q}", "GARCH", p, q, True, False) for p in (1, 2, 3) for q in (1, 2, 3)]
    + [(f"TGARCH_{p}{q}", "GARCH", p, q, False, True) for p in (1, 2, 3) for q in (1, 2, 3)]
)
CODICE_MODELLO = {"ARCH": 0, "GARCH": 1, "EGARCH": 2, "GJR": 3, "TGARCH": 4}


def checkpoint(nome, funzione):
    percorso = os.path.join(CARTELLA_CHECKPOINT, f"{nome}.pkl")
    if os.path.exists(percorso):
        return joblib.load(percorso)
    risultato = funzione()
    joblib.dump(risultato, percorso)
    return risultato


def salva_figura(fig, cartella, nome):
    os.makedirs(cartella, exist_ok=True)
    fig.savefig(os.path.join(cartella, f"{nome}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(cartella, f"{nome}.pdf"), bbox_inches="tight")
    plt.close(fig)


def carica_prezzi(cfg):
    df = pd.read_csv(os.path.join(cfg["cartella_dati"], cfg["file_prezzi"]), dtype={"Data": str})
    df = df.rename(columns={"Data": "Date"})
    if df["Date"].str.fullmatch(r"\d{8}").all():
        df["Date"] = pd.to_datetime(df["Date"], format="%d%m%Y")
    else:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    for c in ("Ultimo", "Apertura", "Massimo", "Minimo"):
        if df[c].dtype == object:
            df[c] = pd.to_numeric(df[c].str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    df = df[(df["Date"] >= cfg["data_inizio"]) & (df["Date"] <= cfg["data_fine"])]
    df = df[["Date", "Ultimo", "Apertura", "Massimo", "Minimo"]].sort_values("Date").reset_index(drop=True)
    df["log_return"] = np.log(df["Ultimo"] / df["Ultimo"].shift(1))
    return df


def indicatori_tecnici(df):
    df = df.copy()
    df["RSI5"] = ta.RSI(df["Ultimo"], timeperiod=5)
    df["RSI20"] = ta.RSI(df["Ultimo"], timeperiod=20)
    df["macd"], df["macdsignal"], df["macdhist"] = ta.MACD(df["Ultimo"], fastperiod=12, slowperiod=26, signalperiod=9)
    df["slowk"], df["slowd"] = ta.STOCH(df["Massimo"], df["Minimo"], df["Ultimo"], fastk_period=5,
                                        slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0)
    df["WR5"] = ta.WILLR(df["Massimo"], df["Minimo"], df["Ultimo"], timeperiod=5)
    df["WR20"] = ta.WILLR(df["Massimo"], df["Minimo"], df["Ultimo"], timeperiod=20)
    df["ROC5"] = ta.ROC(df["Ultimo"], timeperiod=5)
    df["ROC20"] = ta.ROC(df["Ultimo"], timeperiod=20)
    df["CCI5"] = ta.CCI(df["Massimo"], df["Minimo"], df["Ultimo"], timeperiod=5)
    df["CCI20"] = ta.CCI(df["Massimo"], df["Minimo"], df["Ultimo"], timeperiod=20)
    df["NATR5"] = ta.NATR(df["Massimo"], df["Minimo"], df["Ultimo"], timeperiod=5)
    df["NATR20"] = ta.NATR(df["Massimo"], df["Minimo"], df["Ultimo"], timeperiod=20)
    df["TRANGE"] = ta.TRANGE(df["Massimo"], df["Minimo"], df["Ultimo"])
    df["ADX14"] = ta.ADX(df["Massimo"], df["Minimo"], df["Ultimo"], timeperiod=14)
    df["log_return"] = np.log(df["Ultimo"] / df["Ultimo"].shift(1))
    return df


def prepara_dati(df, cfg):
    df = indicatori_tecnici(df)
    df.dropna(subset=FEATURES, inplace=True)
    df.reset_index(drop=True, inplace=True)

    media = df[FEATURES].rolling(window=cfg["finestra_standardizzazione"]).mean().shift(1)
    dev = df[FEATURES].rolling(window=cfg["finestra_standardizzazione"]).std().shift(1)
    dati = (df[FEATURES] - media) / dev
    cols_x = [c for c in FEATURES if c != "Ultimo"]
    dati[cols_x] = dati[cols_x].clip(-10, 10)
    parametri = pd.DataFrame(index=df.index)
    for col in FEATURES:
        parametri[f"{col}_mean"] = media[col]
        parametri[f"{col}_std"] = dev[col]
    dati.dropna(inplace=True)
    parametri.dropna(inplace=True)
    dati.reset_index(drop=True, inplace=True)
    parametri.reset_index(drop=True, inplace=True)

    tr, va, totale = cfg["train_size"], cfg["validation_size"], len(dati)
    df_aligned = df.iloc[-totale:].reset_index(drop=True)
    parti = {"train": dati.iloc[:tr].copy(), "val": dati.iloc[tr:tr + va].copy(), "test": dati.iloc[tr + va:].copy()}
    date = {"train": df_aligned.iloc[:tr]["Date"], "val": df_aligned.iloc[tr:tr + va]["Date"],
            "test": df_aligned.iloc[tr + va:]["Date"]}

    ts = cfg["time_steps"]
    out = {"df_aligned": df_aligned, "parametri": parametri, "df_test": parti["test"],
           "log_returns": df_aligned.set_index("Date")["log_return"].dropna()}
    for s, dati_s in parti.items():
        valori, target = dati_s.values, dati_s["Ultimo"].values
        out[f"X_{s}"] = np.array([valori[i:i + ts] for i in range(len(dati_s) - ts)])
        out[f"y_{s}"] = np.array([target[i + ts] for i in range(len(dati_s) - ts)])
        out[f"date_{s}"] = date[s].iloc[ts:].reset_index(drop=True)
    return out


@dataclass
class RisultatoGarch:
    name: str
    vol_type: str
    p: int
    q: int
    bic: float
    gamma: float = 0.0
    persistence: float = 0.0
    fitted_result: object = field(default=None, repr=False)
    lb_ok: bool = True


@dataclass
class Semestre:
    inizio: pd.Timestamp
    fine: pd.Timestamp
    winner: str
    vol_type: str
    p: int
    q: int
    persistence: float
    leverage: float


def modello_garch(rendimenti, vol_type, p, q, is_gjr=False, is_tgarch=False):
    if vol_type == "ARCH":
        return arch_model(rendimenti, vol="ARCH", p=p, dist="skewt", rescale=False)
    if vol_type == "EGARCH":
        return arch_model(rendimenti, vol="EGARCH", p=p, o=1, q=q, dist="skewt", rescale=False)
    if is_tgarch:
        return arch_model(rendimenti, vol="GARCH", p=p, o=1, q=q, power=1.0, dist="skewt", rescale=False)
    if is_gjr:
        return arch_model(rendimenti, vol="GARCH", p=p, o=1, q=q, dist="skewt", rescale=False)
    return arch_model(rendimenti, vol="GARCH", p=p, q=q, dist="skewt", rescale=False)


def filtro_stabile(res, rendimenti, p, q, n_taglio=60, tol=0.01):
    try:
        m2 = modello_garch(rendimenti.iloc[n_taglio:], "EGARCH", p, q)
        v1 = float(res.conditional_volatility.iloc[-1])
        v2 = float(m2.fix(res.params).conditional_volatility.iloc[-1])
        return np.isfinite(v2) and abs(v2 / v1 - 1) < tol
    except Exception:
        return False


def stima_egarch(modello, res0, rendimenti, p, q):
    candidati = [res0]
    log_var = np.log(rendimenti.var())
    sv_dist = modello.distribution.starting_values(rendimenti.values / rendimenti.std())
    for b in (0.90, 0.97):
        sv = np.r_[rendimenti.mean(), log_var * (1 - b), [0.15 / p] * p, [-0.1], [b / q] * q, sv_dist]
        try:
            candidati.append(modello.fit(disp="off", show_warning=False, starting_values=sv,
                                         options={"maxiter": 500}))
        except Exception:
            pass
    validi = [c for c in candidati
              if c.convergence_flag == 0 and np.all(np.isfinite(c.params))
              and c.params[[k for k in c.params.index if k.startswith("beta")]].sum() < 1
              and filtro_stabile(c, rendimenti, p, q)]
    return max(validi, key=lambda c: c.loglikelihood) if validi else None


def stima_garch(rendimenti, nome, vol_type, p, q, is_gjr, is_tgarch=False):
    try:
        modello = modello_garch(rendimenti, vol_type, p, q, is_gjr, is_tgarch)
        res = modello.fit(disp="off", show_warning=False, options={"maxiter": 500})
        if vol_type == "EGARCH":
            res = stima_egarch(modello, res, rendimenti, p, q)
            if res is None:
                return None
        par = res.params
        alpha = float(par[[k for k in par.index if k.startswith("alpha")]].values.sum())
        beta = float(par[[k for k in par.index if k.startswith("beta")]].values.sum())
        gamma = float(par[[k for k in par.index if k.startswith("gamma")]].values.sum())
        if vol_type == "EGARCH":
            gamma = -gamma
        z = res.std_resid.dropna().values
        if vol_type == "EGARCH":
            persistenza = beta
        elif is_tgarch:
            persistenza = alpha * np.mean(np.abs(z)) + gamma * np.mean(np.abs(z) * (z < 0)) + beta
        elif is_gjr:
            persistenza = alpha + beta + gamma * np.mean(z < 0)
        else:
            persistenza = alpha + beta
        lb_ok = True
        if len(z) >= 20:
            lb_ok = float(acorr_ljungbox(z ** 2, lags=10, return_df=True)["lb_pvalue"].min()) > 0.05
        tipo = "TGARCH" if is_tgarch else "GJR" if is_gjr else vol_type
        return RisultatoGarch(name=nome, vol_type=tipo, p=p, q=q, bic=float(res.bic), gamma=gamma,
                              persistence=persistenza, fitted_result=res, lb_ok=lb_ok)
    except Exception:
        return None


def garch_adattivo(log_returns, cfg):
    finestra = cfg["garch_finestra_giorni"]
    semestri = pd.date_range(start=log_returns.index[0], end=log_returns.index[-1],
                             freq=cfg["garch_frequenza_selezione"])
    selezioni = []
    for i, fine_sem in enumerate(tqdm(semestri, desc="Selezione GARCH", unit="semestre")):
        inizio_sem = semestri[i - 1] + pd.Timedelta(days=1) if i > 0 else log_returns.index[0]
        fine_stima = inizio_sem - pd.Timedelta(days=1)
        inizio_stima = fine_stima - pd.Timedelta(days=int(finestra * 1.5))
        dati = log_returns[(log_returns.index >= inizio_stima) & (log_returns.index <= fine_stima)]
        predefinito = Semestre(inizio_sem, fine_sem, "GARCH_11_default", "GARCH", 1, 1, 0.9, 0.0)
        if len(dati) < cfg["garch_min_osservazioni"]:
            selezioni.append(predefinito)
            continue
        risultati = [r for r in (stima_garch(dati * 100, n, vt, p, q, gjr, tg)
                                 for n, vt, p, q, gjr, tg in SPECIFICAZIONI_GARCH) if r is not None]
        if not risultati:
            selezioni.append(predefinito)
            continue
        validi = [r for r in risultati if r.lb_ok] or risultati
        v = min(validi, key=lambda r: r.bic)
        selezioni.append(Semestre(inizio_sem, fine_sem, v.name, v.vol_type, v.p, v.q, v.persistence, v.gamma))

    def semestre_di(data):
        for s in selezioni:
            if s.inizio <= data <= s.fine:
                return s
        return selezioni[-1]

    cache, ultimo_valido, righe = {}, {}, []
    for data in tqdm(log_returns.index, desc="Variabili GARCH", unit="giorno"):
        sem = semestre_di(data)
        fine_stima = data - pd.Timedelta(days=1)
        inizio_stima = fine_stima - pd.Timedelta(days=int(finestra * 1.5))
        dati = log_returns[(log_returns.index >= inizio_stima) & (log_returns.index <= fine_stima)]
        chiave = (sem.winner, data.to_period("M"))
        gjr, tg = sem.vol_type == "GJR", sem.vol_type == "TGARCH"

        if chiave not in cache and len(dati) >= cfg["garch_min_osservazioni"]:
            r = stima_garch(dati * 100, sem.winner, sem.vol_type, sem.p, sem.q, is_gjr=gjr, is_tgarch=tg)
            prec = ultimo_valido.get(sem.winner)
            if prec is not None:
                ll_prec = modello_garch(dati * 100, sem.vol_type, sem.p, sem.q, is_gjr=gjr,
                                        is_tgarch=tg).fix(prec.fitted_result.params).loglikelihood
                if r is None or r.fitted_result.loglikelihood < ll_prec:
                    r = prec
            if r is not None:
                ultimo_valido[sem.winner] = r
            cache[chiave] = r

        stima = cache.get(chiave)
        vol = None
        if stima is not None and stima.fitted_result is not None:
            try:
                filtrato = modello_garch(dati * 100, sem.vol_type, sem.p, sem.q, is_gjr=gjr,
                                         is_tgarch=tg).fix(stima.fitted_result.params)
                prev = filtrato.forecast(horizon=1, reindex=False)
                vol = float(np.sqrt(prev.variance.values[-1, 0])) / 100
                shock = float(filtrato.std_resid.iloc[-1])
                persistenza, leva = stima.persistence, stima.gamma
                tipo = CODICE_MODELLO.get(stima.vol_type, 1)
            except Exception:
                vol = None
        if vol is None:
            vol = float(dati.std()) if len(dati) > 1 else 0.01
            shock, persistenza, leva, tipo = 0.0, 0.9, 0.0, 1
        righe.append({"Date": data, "garch_cond_vol": vol, "garch_std_resid": shock,
                      "garch_persistence": persistenza, "garch_leverage": leva, "garch_model_type": tipo})
    return {"garch_df": pd.DataFrame(righe), "selezioni": selezioni}


def grafico_garch(garch, cartella):
    gdf, sel = garch["garch_df"].set_index("Date"), garch["selezioni"]
    conteggi = {}
    for s in sel:
        conteggi[s.vol_type] = conteggi.get(s.vol_type, 0) + 1
    fig = plt.figure(figsize=(14, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(gdf.index, gdf["garch_cond_vol"] * 100, color="orange", linewidth=0.7, alpha=0.9)
    ax1.set_title("Volatilità condizionata GARCH (% giornaliera)")
    ax1.set_ylabel("Vol. cond. (%)")
    ax1.grid(True, alpha=0.3)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.bar(list(conteggi.keys()), list(conteggi.values()), color="steelblue", edgecolor="white")
    ax3.set_title("Frequenza Modelli GARCH Selezionati")
    ax3.set_ylabel("Numero semestri")
    ax3.grid(True, alpha=0.3)
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.plot([s.inizio for s in sel], [s.persistence for s in sel], marker="o", color="purple", linewidth=1.5)
    ax4.axhline(y=0.9, color="red", linestyle="--", alpha=0.5)
    ax4.set_title("Persistenza Volatilità per Semestre")
    ax4.set_ylabel("Persistenza")
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis="x", rotation=30)
    ax5 = fig.add_subplot(gs[2, :])
    ax5.bar(range(len(sel)), [s.leverage for s in sel],
            color=["red" if s.leverage < 0 else "green" for s in sel])
    ax5.axhline(y=0, color="black", linewidth=0.8)
    ax5.set_title("Effetto Leva per Semestre")
    ax5.set_ylabel("γ")
    ax5.grid(True, alpha=0.3)
    salva_figura(fig, cartella, "03_garch_analysis")


def leggi_notizie(cfg):
    fn = pd.read_csv(os.path.join(cfg["cartella_dati"], cfg["file_fnspid"]),
                     usecols=["date_utc", "title"], low_memory=False)
    fn = fn.rename(columns={"date_utc": "Date", "title": "text"})
    fn["Date"] = pd.to_datetime(fn["Date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    fn["source"] = "news_clean"
    fn = fn[["Date", "text", "source"]].dropna(subset=["Date", "text"])
    fn = fn[fn["text"].str.len() > 10]

    kg = pd.read_csv(os.path.join(cfg["cartella_dati"], cfg["file_kaggle"]),
                     usecols=["Title", "Date"], low_memory=False)
    kg["Date"] = pd.to_datetime(kg["Date"], errors="coerce", utc=True).dt.tz_convert(None)
    kg["text"] = kg["Title"].fillna("").str.strip().str[:512]
    kg["source"] = "Kaggle_SP500"
    kg = kg[["Date", "text", "source"]].dropna(subset=["Date", "text"])
    kg = kg[kg["text"].str.len() > 10]

    notizie = pd.concat([fn, kg], ignore_index=True)
    notizie["_k"] = notizie["text"].str.lower().str.strip().str[:200]
    notizie = notizie.drop_duplicates(subset=["Date", "_k"]).drop(columns=["_k"])
    return notizie.sort_values("Date").reset_index(drop=True)


def punteggi_finbert(cfg):
    percorso = os.path.join(cfg["cartella_dati"], cfg["file_punteggi"][cfg["notizie"]])
    if os.path.exists(percorso):
        return pd.read_csv(percorso, parse_dates=["Date"])
    if cfg["notizie"] == "filtrate":
        sys.exit(f"File {percorso} non trovato: crearlo con filtro_notizie.py (vedi README).")
    notizie = leggi_notizie(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["finbert_modello"])
    modello = AutoModelForSequenceClassification.from_pretrained(cfg["finbert_modello"]).to(DEVICE).eval()
    etichette = modello.config.id2label
    pos = next((k for k, v in etichette.items() if v.lower() == "positive"), 0)
    neg = next((k for k, v in etichette.items() if v.lower() == "negative"), 1)
    testi, punteggi, bs = notizie["text"].fillna("").tolist(), [], cfg["finbert_batch"]
    for i in tqdm(range(0, len(testi), bs), desc="FinBERT", unit="batch"):
        enc = tokenizer(testi[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            prob = F.softmax(modello(**enc).logits, dim=-1).cpu().numpy()
        punteggi.extend((prob[:, pos] - prob[:, neg]).tolist())
    notizie["finbert_score"] = punteggi
    notizie.to_csv(percorso, index=False)
    return notizie


def sentiment_giornaliero(cfg, giorni_borsa):
    notizie = punteggi_finbert(cfg)
    notizie["Date"] = pd.to_datetime(notizie["Date"], errors="coerce").dt.normalize()
    notizie = notizie.dropna(subset=["Date"])
    date_n = notizie["Date"].values
    punteggi = notizie["finbert_score"]
    ordinate = notizie["Date"].is_monotonic_increasing
    giorni = pd.DatetimeIndex(sorted(pd.to_datetime(giorni_borsa))).normalize()
    righe = []
    for i, giorno in enumerate(tqdm(giorni, desc="Sentiment giornaliero", unit="giorno")):
        fine = giorno - pd.Timedelta(days=1)
        inizio = giorni[i - 1] if i > 0 else fine
        if ordinate:
            a = np.searchsorted(date_n, np.datetime64(inizio), side="left")
            b = np.searchsorted(date_n, np.datetime64(fine), side="right")
            sotto = punteggi.iloc[a:b].dropna()
        else:
            sotto = punteggi[(notizie["Date"] >= inizio) & (notizie["Date"] <= fine)].dropna()
        if len(sotto) == 0:
            righe.append({"Date": giorno, "sentiment_score": 0.0, "n_articles": 0,
                          "sentiment_std": 0.0, "neg_share": 0.0})
        else:
            pesi = np.linspace(0.5, 1.0, len(sotto))
            righe.append({"Date": giorno,
                          "sentiment_score": round(float(np.average(sotto.values, weights=pesi)), 6),
                          "n_articles": len(sotto),
                          "sentiment_std": round(float(sotto.std()), 6),
                          "neg_share": round(float((sotto < cfg["soglia_negative"]).mean()), 6)})
    sent = pd.DataFrame(righe)
    sent["Date"] = pd.to_datetime(sent["Date"])
    return sent


def finestra_sentiment(sent, nw):
    s = sent.copy()
    s["Date"] = pd.to_datetime(s["Date"]).dt.normalize()
    s = s.set_index("Date").sort_index()
    w = s["n_articles"].astype(float)
    den = w.rolling(nw, min_periods=1).sum()
    out = pd.DataFrame(index=s.index)
    for c in ("sentiment_score", "sentiment_std", "neg_share"):
        out[c] = ((s[c] * w).rolling(nw, min_periods=1).sum() / den.replace(0, np.nan)).fillna(0.0)
    out["n_articles"] = den
    return out[SENT_COLS]


def costruisci_rete(n_feat, ts, u1, u2, u3, fd, dr, lr):
    inp = Input(shape=(ts, n_feat))
    x = Bidirectional(LSTM(u1, return_sequences=True))(inp)
    x = Dropout(dr)(x)
    x = Bidirectional(LSTM(u2, return_sequences=True))(x)
    x = Dropout(dr)(x)
    x = Bidirectional(LSTM(u3, return_sequences=True))(x)
    x = Dropout(dr)(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = Dense(fd, activation="relu")(x)
    out = Dense(1, activation="linear")(x)
    modello = Model(inputs=inp, outputs=out)
    modello.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
    return modello


def blocchi_oof(n, n_blocchi, quota_iniziale):
    inizio = int(round(n * quota_iniziale))
    return [b for b in np.array_split(np.arange(inizio, n), n_blocchi) if len(b) > 0]


def addestra_seed(seed, feat, garch, sent, cfg, cartella):
    prove = os.path.join(cartella, "modelli", "prove")
    os.makedirs(prove, exist_ok=True)
    tf.keras.utils.set_random_seed(seed)
    seed_ott = cfg["seed_ottimizzazione"] if cfg["seed_ottimizzazione"] is not None else seed
    X_tr, y_tr, X_va, y_va, X_te = feat["X_train"], feat["y_train"], feat["X_val"], feat["y_val"], feat["X_test"]
    n_feat, ts = X_tr.shape[2], cfg["time_steps"]
    gdf = garch["garch_df"].set_index("Date")

    def var_garch(date):
        return gdf.reindex(date.values)[GARCH_COLS].ffill().fillna(0).values

    finestre = {nw: finestra_sentiment(sent, nw) for nw in cfg["finestre_notizie"]}

    def obiettivo_rete(trial):
        u1 = trial.suggest_int("bilstm_units_l1", 32, 256, step=32)
        u2 = trial.suggest_int("bilstm_units_l2", 16, 128, step=16)
        u3 = trial.suggest_int("bilstm_units_l3", 8, 64, step=8)
        fd = trial.suggest_int("feature_dim", 8, 64, step=8)
        lr = trial.suggest_float("bilstm_lr", 1e-4, 5e-3, log=True)
        ep = trial.suggest_int("bilstm_epochs", 30, 50)
        bs = trial.suggest_categorical("bilstm_batch_size", [32, 64, 128])
        dr = trial.suggest_float("dropout_rate", 0.1, 0.5)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        rete = costruisci_rete(n_feat, ts, u1, u2, u3, fd, dr, lr)
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        storia = rete.fit(X_tr, y_tr, epochs=ep, batch_size=bs, validation_data=(X_va, y_va),
                          callbacks=[stop], verbose=0)
        rete.save(os.path.join(prove, f"rete_{trial.number}.keras"))
        trial.set_user_attr("best_epoch", int(np.argmin(storia.history["val_loss"])) + 1)
        return float(np.sqrt(mean_squared_error(y_va, rete.predict(X_va, verbose=0).ravel())))

    studio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed_ott))
    studio.optimize(obiettivo_rete, n_trials=cfg["n_trials_rete"],
                    callbacks=[lambda st, t: log.info(f"  rete, prova {t.number}: RMSE validation {t.value:.6f}")])
    bp, migliore = studio.best_params, studio.best_trial.number
    epoche = studio.best_trial.user_attrs["best_epoch"]

    oof = np.full(len(X_tr), np.nan)
    for k, blocco in enumerate(blocchi_oof(len(X_tr), cfg["oof_blocchi"], cfg["oof_quota_iniziale"]), 1):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed + k)
        rete_k = costruisci_rete(n_feat, ts, bp["bilstm_units_l1"], bp["bilstm_units_l2"], bp["bilstm_units_l3"],
                                 bp["feature_dim"], bp["dropout_rate"], bp["bilstm_lr"])
        rete_k.fit(X_tr[:blocco[0]], y_tr[:blocco[0]], epochs=epoche, batch_size=bp["bilstm_batch_size"], verbose=0)
        oof[blocco] = rete_k.predict(X_tr[blocco], verbose=0).ravel()
    oi = np.where(~np.isnan(oof))[0]

    tf.keras.backend.clear_session()
    rete = tf.keras.models.load_model(os.path.join(prove, f"rete_{migliore}.keras"))
    rete.save(os.path.join(cartella, "modelli", "rete.keras"))
    pred_va = rete.predict(X_va, verbose=0).ravel()
    pred_te = rete.predict(X_te, verbose=0).ravel()
    y_lgbm = y_tr[oi] - oof[oi]

    def crea_lgbm(p):
        return lgb.LGBMRegressor(objective="mse", n_estimators=p["lgbm_n_estimators"], learning_rate=p["lgbm_lr"],
                                 num_leaves=p["lgbm_num_leaves"], max_depth=p["lgbm_max_depth"],
                                 reg_alpha=p["lgbm_reg_alpha"], reg_lambda=p["lgbm_reg_lambda"],
                                 colsample_bytree=p["lgbm_colsample"],
                                 min_child_samples=p["lgbm_min_child_samples"],
                                 random_state=seed_ott, n_jobs=-1, verbose=-1)

    def ingressi(previsione, date, nw, usa_sent):
        s = finestre[nw].reindex(date.values)[SENT_COLS if usa_sent else []].fillna(0).values
        return np.hstack([previsione[:, None], var_garch(date), s])

    previsioni = {}
    parametri_lgbm = {}
    for nome, usa_sent in VERSIONI:
        finestre_v = cfg["finestre_notizie"] if usa_sent else [1]
        X_l_tr = {nw: ingressi(oof, feat["date_train"], nw, usa_sent)[oi] for nw in finestre_v}
        X_l_va = {nw: ingressi(pred_va, feat["date_val"], nw, usa_sent) for nw in finestre_v}

        def obiettivo_lgbm(trial, finestre_v=finestre_v, X_l_tr=X_l_tr, X_l_va=X_l_va):
            p = {"news_window_days": trial.suggest_categorical("news_window_days", finestre_v),
                 "lgbm_n_estimators": trial.suggest_int("lgbm_n_estimators", 50, 1000),
                 "lgbm_lr": trial.suggest_float("lgbm_lr", 0.001, 0.1, log=True),
                 "lgbm_num_leaves": trial.suggest_int("lgbm_num_leaves", 4, 64),
                 "lgbm_max_depth": trial.suggest_int("lgbm_max_depth", 2, 15),
                 "lgbm_reg_alpha": trial.suggest_float("lgbm_reg_alpha", 1e-4, 1.0, log=True),
                 "lgbm_reg_lambda": trial.suggest_float("lgbm_reg_lambda", 1e-4, 1.0, log=True),
                 "lgbm_colsample": trial.suggest_float("lgbm_colsample", 0.6, 1.0),
                 "lgbm_min_child_samples": trial.suggest_int("lgbm_min_child_samples", 10, 100)}
            nw = p["news_window_days"]
            m = crea_lgbm(p).fit(X_l_tr[nw], y_lgbm, categorical_feature=CAT_IDX)
            return float(np.sqrt(mean_squared_error(y_va, pred_va + m.predict(X_l_va[nw]))))

        studio_l = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed_ott))
        studio_l.optimize(obiettivo_lgbm, n_trials=cfg["n_trials_lgbm"])
        bl = studio_l.best_params
        nw = bl["news_window_days"]
        lgbm = crea_lgbm(bl).fit(X_l_tr[nw], y_lgbm, categorical_feature=CAT_IDX)
        joblib.dump(lgbm, os.path.join(cartella, "modelli", f"lightgbm_{nome}.pkl"))
        previsioni[nome] = pred_te + lgbm.predict(ingressi(pred_te, feat["date_test"], nw, usa_sent))
        parametri_lgbm[nome] = bl
        log.info(f"  LightGBM {nome}: RMSE validation {studio_l.best_value:.6f}")

    def in_dollari(y_norm):
        idx = feat["df_test"].index[-len(y_norm):]
        return y_norm * feat["parametri"].loc[idx, "Ultimo_std"].values + feat["parametri"].loc[idx, "Ultimo_mean"].values

    chiusura = feat["df_aligned"].set_index("Date")["Ultimo"].shift(1)
    date_test = pd.DatetimeIndex(feat["date_test"].values)
    tabella = pd.DataFrame({"Date": date_test, "reale": in_dollari(feat["y_test"])})
    for nome, _ in VERSIONI:
        tabella[f"prev_{nome}"] = in_dollari(previsioni[nome])
    tabella["prev_bilstm"] = in_dollari(pred_te)
    tabella["prev_random_walk"] = chiusura.reindex(date_test).values
    tabella.to_csv(os.path.join(cartella, "previsioni_test.csv"), index=False)

    def py(d):
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}
    with open(os.path.join(cartella, "parametri.json"), "w") as f:
        json.dump({"seed": seed, "seed_ottimizzazione": seed_ott, "bilstm_params": py(bp),
                   "lgbm_params": {n: py(p) for n, p in parametri_lgbm.items()}}, f, indent=2)
    shutil.rmtree(prove, ignore_errors=True)
    return tabella


def leggi_seed(cartella_modo):
    out = {}
    seeds = sorted(int(os.path.basename(d)[4:]) for d in glob.glob(os.path.join(cartella_modo, "seed*"))
                   if os.path.basename(d)[4:].isdigit())
    for s in seeds:
        f = os.path.join(cartella_modo, f"seed{s}", "previsioni_test.csv")
        if os.path.exists(f):
            out[s] = pd.read_csv(f, parse_dates=["Date"])
    return out


def metriche(y, p):
    e = y - p
    return {"RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
            "MAPE": float(np.mean(np.abs(e / y)) * 100)}


def diebold_mariano(d):
    n, m = len(d), d.mean()
    dc = d - m
    stat = m / np.sqrt(np.mean(dc ** 2) / n) * np.sqrt((n - 1) / n)
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1)


def ic_bootstrap(d, cfg):
    rng, n, blocco = np.random.default_rng(0), len(d), cfg["blocco_bootstrap"]
    nb = int(np.ceil(n / blocco))
    medie = np.empty(cfg["n_bootstrap"])
    for b in range(cfg["n_bootstrap"]):
        inizi = rng.integers(0, n - blocco + 1, size=nb)
        medie[b] = d[(inizi[:, None] + np.arange(blocco)).ravel()[:n]].mean()
    return np.percentile(medie, [2.5, 97.5])


def confronto(nome, y, a, b, cfg):
    la, lb = (y - a) ** 2, (y - b) ** 2
    d = la - lb
    dm, p = diebold_mariano(d)
    lo, hi = ic_bootstrap(d, cfg)
    base = lb.mean()
    return {"Confronto": nome,
            "Variazione RMSE %": round((np.sqrt(1 + d.mean() / base) - 1) * 100, 2),
            "IC 95% inferiore %": round((np.sqrt(1 + lo / base) - 1) * 100, 2),
            "IC 95% superiore %": round((np.sqrt(1 + hi / base) - 1) * 100, 2),
            "Statistica DM": round(dm, 2), "p-value": round(p, 4)}


def grafico_prezzi_rendimenti(df, cartella):
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.3, 4.8), sharex=True)
    a1.plot(df["Date"], df["Ultimo"], color="#1f4e79", lw=0.8)
    a1.set_ylabel("Prezzo di chiusura (punti)")
    a1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    a2.plot(df["Date"], df["log_return"] * 100, color="#1f4e79", lw=0.5)
    a2.axhline(0, color="black", lw=0.5)
    a2.set_ylabel("Rendimento logaritmico (%)")
    a2.xaxis.set_major_locator(mdates.YearLocator(2))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a2.set_xlim(df["Date"].iloc[0], df["Date"].iloc[-1])
    fig.tight_layout()
    salva_figura(fig, cartella, "01_prezzi_rendimenti")
    plt.rcdefaults()


def grafico_sentiment(sent, cartella):
    d = sent.set_index("Date").sort_index().loc["2010-01-01":"2023-12-31"]
    insiemi = [("Training set", "2010-01-01", "2020-12-31", None),
               ("Validation set", "2021-01-01", "2022-12-31", "#fdf0d5"),
               ("Test set", "2023-01-01", "2023-12-31", "#fde0c5")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.2))
    for ax in (ax1, ax2):
        for _, ini, fin, colore in insiemi:
            if colore:
                ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fin), color=colore, lw=0, zorder=0)
        ax.grid(True, color="#e0e0e0", lw=0.5, zorder=0)
        for lato in ("top", "right"):
            ax.spines[lato].set_visible(False)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(d.index[0], pd.Timestamp("2024-01-01"))
    ax1.plot(d.index, d["sentiment_score"], color="forestgreen", lw=0.6)
    ax1.axhline(0, color="black", lw=0.6, ls="--")
    ax1.set_title("Sentiment medio giornaliero (FinBERT)")
    ax1.set_ylabel("Punteggio")
    ax2.bar(d.index, d["n_articles"], width=1.0, color="steelblue", alpha=0.85, lw=0)
    ax2.set_title("Numero di notizie al giorno")
    ax2.set_ylabel("Numero di notizie")
    alto = ax2.get_ylim()[1]
    for nome, ini, fin, _ in insiemi:
        centro = pd.Timestamp(ini) + (pd.Timestamp(fin) - pd.Timestamp(ini)) / 2
        ax2.text(centro, alto * 0.97, nome.replace(" set", "\nset"), ha="center", va="top",
                 fontsize=7, color="#404040")
    fig.tight_layout()
    salva_figura(fig, cartella, "sentiment_prezzo")
    plt.rcdefaults()


def grafico_previsioni(date, reale, previsione, cartella):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(date, reale, color="blue", lw=1.4, label="Valori Reali")
    ax.plot(date, previsione, color="red", lw=1.1, ls="--", label="Previsioni")
    ax.set_ylabel("Prezzo ($)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    salva_figura(fig, cartella, "previsioni_media_prezzo_completo")


def confronti(cfg):
    prev = leggi_seed(CARTELLA_MODO)
    seeds = sorted(prev)
    ref = prev[seeds[0]]
    y = ref["reale"].values
    for s in seeds:
        if not (prev[s]["Date"].equals(ref["Date"]) and np.allclose(prev[s]["reale"], y)):
            sys.exit(f"Il test set del seed {s} è diverso da quello del seed {seeds[0]}.")
    tabelle = os.path.join(CARTELLA_MODO, "tabelle")
    os.makedirs(tabelle, exist_ok=True)
    colonne = {"Integrato completo": "prev_completo", "Integrato senza notizie": "prev_senza_sentiment",
               "BiLSTM": "prev_bilstm"}

    righe = [{"Seed": s, "Modello": n, **{k: round(v, 2) for k, v in metriche(y, prev[s][c].values).items()}}
             for s in seeds for n, c in colonne.items()]
    pd.DataFrame(righe).to_csv(os.path.join(tabelle, "metriche_per_seed.csv"), index=False)

    media = {n: np.mean([prev[s][c].values for s in seeds], axis=0) for n, c in colonne.items()}
    media["Random Walk"] = ref["prev_random_walk"].values
    righe = [{"Modello": n, **{k: round(v, 2) for k, v in metriche(y, p).items()}} for n, p in media.items()]
    pd.DataFrame(righe).to_csv(os.path.join(tabelle, "metriche_previsione_media.csv"), index=False)

    c, s_, b, rw = (media["Integrato completo"], media["Integrato senza notizie"],
                    media["BiLSTM"], media["Random Walk"])
    righe = [confronto("Completo vs senza notizie", y, c, s_, cfg),
             confronto("Senza notizie vs BiLSTM", y, s_, b, cfg),
             confronto("Completo vs BiLSTM", y, c, b, cfg),
             confronto("BiLSTM vs Random Walk", y, b, rw, cfg),
             confronto("Senza notizie vs Random Walk", y, s_, rw, cfg),
             confronto("Completo vs Random Walk", y, c, rw, cfg)]
    pd.DataFrame(righe).to_csv(os.path.join(tabelle, "confronti.csv"), index=False)

    grafico_previsioni(ref["Date"], y, c, os.path.join(CARTELLA_MODO, "grafici"))

    cartella_f = os.path.join(cfg["cartella_risultati"], "notizie_filtrate")
    cartella_nf = os.path.join(cfg["cartella_risultati"], "notizie_non_filtrate")
    pf, pnf = leggi_seed(cartella_f), leggi_seed(cartella_nf)
    comuni = sorted(set(pf) & set(pnf))
    if comuni:
        cf = np.mean([pf[s]["prev_completo"].values for s in comuni], axis=0)
        cnf = np.mean([pnf[s]["prev_completo"].values for s in comuni], axis=0)
        senza = np.mean([pf[s]["prev_senza_sentiment"].values for s in comuni], axis=0)
        yf = pf[comuni[0]]["reale"].values
        righe = [confronto("Completo non filtrato vs senza notizie", yf, cnf, senza, cfg),
                 confronto("Completo filtrato vs completo non filtrato", yf, cf, cnf, cfg)]
        pd.DataFrame(righe).to_csv(os.path.join(cfg["cartella_risultati"], "confronti_notizie_non_filtrate.csv"),
                                   index=False)
    log.info(f"Tabelle salvate in {tabelle}")


def main():
    cfg = CONFIG
    if cfg["notizie"] not in ("filtrate", "non_filtrate"):
        sys.exit("CONFIG['notizie'] deve essere 'filtrate' oppure 'non_filtrate'.")
    inizio = time.time()
    df = checkpoint("prezzi", lambda: carica_prezzi(cfg))
    feat = checkpoint("dati_prezzo", lambda: prepara_dati(df, cfg))
    garch = checkpoint("garch_adattivo", lambda: garch_adattivo(feat["log_returns"], cfg))
    sent = checkpoint(f"sentiment_{cfg['notizie']}",
                      lambda: sentiment_giornaliero(cfg, pd.DatetimeIndex(feat["df_aligned"]["Date"].values)))

    grafici = os.path.join(CARTELLA_MODO, "grafici")
    grafico_prezzi_rendimenti(df, grafici)
    grafico_garch(garch, grafici)
    grafico_sentiment(sent, grafici)

    seed = cfg["seed"]
    cartella = os.path.join(CARTELLA_MODO, f"seed{seed}")
    if cfg["riusa_risultati"] and os.path.exists(os.path.join(cartella, "previsioni_test.csv")):
        log.info(f"Seed {seed}: risultati già presenti, addestramento saltato")
    else:
        log.info(f"Seed {seed}: addestramento")
        addestra_seed(seed, feat, garch, sent, cfg, cartella)

    confronti(cfg)
    log.info(f"Completato in {(time.time() - inizio) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
