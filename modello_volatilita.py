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
import matplotlib.dates as mdates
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
    "validation_size": 252,
    "fine_training": "2020-12-31",
    "orizzonte": 5,

    "seed": 42,

    "time_steps": 30,
    "finestra_standardizzazione": 30,

    "garch_frequenza_selezione": "6ME",
    "garch_finestra_giorni": 504,
    "garch_min_osservazioni": 120,

    "finbert_modello": "ProsusAI/finbert",
    "finbert_batch": 16,
    "soglia_negative": -0.5,
    "finestre_notizie": [1, 3, 5],

    "n_trials_rete": 50,
    "n_trials_lgbm": 100,
    "oof_blocchi": 4,
    "oof_quota_iniziale": 0.4,

    "ritardi_newey_west": 4,
    "blocco_bootstrap": 10,
    "n_bootstrap": 5000,

    "cartella_risultati": "risultati_volatilita",
    "riusa_risultati": True,
}

CARTELLA_CHECKPOINT = os.path.join(CONFIG["cartella_risultati"], "checkpoint")
CARTELLA_MODO = os.path.join(CONFIG["cartella_risultati"], f"notizie_{CONFIG['notizie']}")
for c in (CARTELLA_CHECKPOINT, CARTELLA_MODO):
    os.makedirs(c, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout),
                              logging.FileHandler(os.path.join(CARTELLA_MODO, "log.txt"), encoding="utf-8")])
log = logging.getLogger("volatilita")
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
GARCH_STRUTTURALI = ["garch_std_resid", "garch_persistence", "garch_leverage", "garch_model_type"]
SENT_COLS = ["sentiment_score", "n_articles", "sentiment_std", "neg_share"]
CAT_IDX = [1 + 3 + GARCH_STRUTTURALI.index("garch_model_type")]
POS_SENT = list(range(1 + 3 + len(GARCH_STRUTTURALI), 1 + 3 + len(GARCH_STRUTTURALI) + len(SENT_COLS)))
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
MODELLI = ["naive", "har", "garch11", "bilstm", "integrato_senza_sentiment", "integrato_completo"]
IN_LOG = ["har", "bilstm", "integrato_senza_sentiment", "integrato_completo"]
APPRESI = ["integrato_completo", "integrato_senza_sentiment", "bilstm"]
NOMI = {"naive": "Naive", "har": "HAR", "garch11": "GARCH(1,1)", "bilstm": "BiLSTM",
        "integrato_senza_sentiment": "Integrato senza notizie", "integrato_completo": "Integrato completo"}


def checkpoint(nome, funzione):
    percorso = os.path.join(CARTELLA_CHECKPOINT, f"{nome}.pkl")
    if os.path.exists(percorso):
        return joblib.load(percorso)
    risultato = funzione()
    joblib.dump(risultato, percorso)
    return risultato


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


def log_minimo(x, eps=1e-5):
    return np.log(np.maximum(np.asarray(x, dtype=float), eps))


def prepara_dati(df, cfg):
    h = cfg["orizzonte"]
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
    df.dropna(subset=FEATURES, inplace=True)
    df.reset_index(drop=True, inplace=True)

    r2 = df["log_return"] ** 2
    df["rv1_p"] = df["log_return"].abs()
    df["rv5_p"] = np.sqrt(r2.rolling(5).mean())
    df["rv22_p"] = np.sqrt(r2.rolling(22).mean())
    df["rv_fut"] = np.sqrt(r2[::-1].rolling(h).mean()[::-1])

    media = df[FEATURES].rolling(window=cfg["finestra_standardizzazione"]).mean().shift(1)
    dev = df[FEATURES].rolling(window=cfg["finestra_standardizzazione"]).std().shift(1)
    dati = ((df[FEATURES] - media) / dev).clip(-10, 10)
    tenere = dati.notna().all(axis=1)
    dati = dati[tenere].reset_index(drop=True)
    df_aligned = df[tenere].reset_index(drop=True)

    tr, va, n = cfg["train_size"], cfg["validation_size"], len(df_aligned)
    insieme = np.array(["train"] * tr + ["val"] * va + ["test"] * (n - tr - va))

    lrv5 = log_minimo(df_aligned["rv5_p"])
    dati["log_rv5_passata"] = (lrv5 - lrv5[:tr].mean()) / lrv5[:tr].std()
    colonne = FEATURES + ["log_rv5_passata"]

    y_log = np.log(df_aligned["rv_fut"].values)
    idx = np.arange(n)
    limiti = {"train": (0, tr), "val": (tr, tr + va), "test": (tr + va, n)}
    valido = np.zeros(n, dtype=bool)
    for a, b in limiti.values():
        valido[(idx >= a) & (idx + h - 1 <= b - 1)] = True
    valido &= np.isfinite(y_log)
    mu_y, sd_y = y_log[valido & (insieme == "train")].mean(), y_log[valido & (insieme == "train")].std()
    y_norm = (y_log - mu_y) / sd_y

    prec = df_aligned[["rv1_p", "rv5_p", "rv22_p"]].shift(1)
    har = pd.DataFrame({"log_rv1": log_minimo(prec["rv1_p"]), "log_rv5": log_minimo(prec["rv5_p"]),
                        "log_rv22": log_minimo(prec["rv22_p"])})
    naive = prec["rv5_p"].values

    ts, valori, out = cfg["time_steps"], dati[colonne].values, {}
    for s, (a, b) in limiti.items():
        js = [j for j in range(max(a, ts), b) if valido[j]]
        out[s] = {"X": np.array([valori[j - ts:j] for j in js]), "y": y_norm[js], "y_log": y_log[js],
                  "rv_true": df_aligned["rv_fut"].values[js],
                  "dates": df_aligned["Date"].iloc[js].reset_index(drop=True),
                  "har": har.iloc[js].reset_index(drop=True), "naive": naive[js]}
    return {"df_aligned": df_aligned, "mu_y": mu_y, "sd_y": sd_y, "data": out, "n_feat": len(colonne),
            "log_returns": df_aligned.set_index("Date")["log_return"].dropna()}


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


def garch11_cinque_giorni(log_returns, cfg):
    h = cfg["orizzonte"]
    r = log_returns * 100
    stima = arch_model(r[r.index <= pd.Timestamp(cfg["fine_training"])], vol="GARCH", p=1, q=1,
                       dist="skewt", rescale=False).fit(disp="off", show_warning=False)
    completo = arch_model(r, vol="GARCH", p=1, q=1, dist="skewt", rescale=False).fix(stima.params)
    varianza = completo.forecast(horizon=h, start=0, reindex=False).variance.iloc[:, :h].mean(axis=1)
    return pd.Series(np.sqrt(varianza.values) / 100, index=varianza.index).shift(1).rename("garch11_5g").to_frame()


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


def addestra_seed(seed, feat, g11, garch, sent, cfg, cartella):
    prove = os.path.join(cartella, "modelli", "prove")
    os.makedirs(prove, exist_ok=True)
    tf.keras.utils.set_random_seed(seed)
    D, mu_y, sd_y, ts, n_feat = feat["data"], feat["mu_y"], feat["sd_y"], cfg["time_steps"], feat["n_feat"]
    tr, va, te = D["train"], D["val"], D["test"]

    def x_har(o):
        return np.column_stack([np.ones(len(o["har"])), o["har"].values])
    beta_har = np.linalg.lstsq(x_har(tr), tr["y_log"], rcond=None)[0]
    har_log = {s: x_har(D[s]) @ beta_har for s in D}

    g11_s = {s: g11.reindex(pd.DatetimeIndex(D[s]["dates"])) for s in D}
    gdf = garch["garch_df"].set_index("Date")[GARCH_STRUTTURALI].sort_index().ffill()
    gstr = {s: gdf.reindex(pd.DatetimeIndex(D[s]["dates"])).ffill().fillna(0).values for s in D}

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
        storia = rete.fit(tr["X"], tr["y"], epochs=ep, batch_size=bs, validation_data=(va["X"], va["y"]),
                          callbacks=[stop], verbose=0)
        rete.save(os.path.join(prove, f"rete_{trial.number}.keras"))
        trial.set_user_attr("best_epoch", int(np.argmin(storia.history["val_loss"])) + 1)
        return float(np.sqrt(mean_squared_error(va["y"], rete.predict(va["X"], verbose=0).ravel())))

    studio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    studio.optimize(obiettivo_rete, n_trials=cfg["n_trials_rete"],
                    callbacks=[lambda st, t: log.info(f"  rete, prova {t.number}: RMSE validation {t.value:.6f}")])
    bp, migliore = studio.best_params, studio.best_trial.number
    epoche = studio.best_trial.user_attrs["best_epoch"]

    oof = np.full(len(tr["X"]), np.nan)
    for k, blocco in enumerate(blocchi_oof(len(tr["X"]), cfg["oof_blocchi"], cfg["oof_quota_iniziale"]), 1):
        fine = max(blocco[0] - (cfg["orizzonte"] - 1), 1)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed + k)
        rete_k = costruisci_rete(n_feat, ts, bp["bilstm_units_l1"], bp["bilstm_units_l2"], bp["bilstm_units_l3"],
                                 bp["feature_dim"], bp["dropout_rate"], bp["bilstm_lr"])
        rete_k.fit(tr["X"][:fine], tr["y"][:fine], epochs=epoche, batch_size=bp["bilstm_batch_size"], verbose=0)
        oof[blocco] = rete_k.predict(tr["X"][blocco], verbose=0).ravel()
    oi = np.where(~np.isnan(oof))[0]

    tf.keras.backend.clear_session()
    rete = tf.keras.models.load_model(os.path.join(prove, f"rete_{migliore}.keras"))
    rete.save(os.path.join(cartella, "modelli", "rete.keras"))
    pred_b = {"val": rete.predict(va["X"], verbose=0).ravel(), "test": rete.predict(te["X"], verbose=0).ravel()}

    finestre = {nw: finestra_sentiment(sent, nw) for nw in cfg["finestre_notizie"]}

    def extra(s, nw, usa_sent):
        parti = [D[s]["har"].values, gstr[s]]
        if usa_sent:
            parti.append(finestre[nw].reindex(pd.DatetimeIndex(D[s]["dates"]))[SENT_COLS].fillna(0).values)
        return np.hstack(parti)

    def crea_lgbm(p):
        return lgb.LGBMRegressor(objective="mse", n_estimators=p["lgbm_n_estimators"], learning_rate=p["lgbm_lr"],
                                 num_leaves=p["lgbm_num_leaves"], max_depth=p["lgbm_max_depth"],
                                 reg_alpha=p["lgbm_reg_alpha"], reg_lambda=p["lgbm_reg_lambda"],
                                 colsample_bytree=p["lgbm_colsample"],
                                 min_child_samples=p["lgbm_min_child_samples"],
                                 random_state=seed, n_jobs=-1, verbose=-1)

    secondo = {}
    for nome, usa_sent in VERSIONI:
        finestre_v = cfg["finestre_notizie"] if usa_sent else [cfg["finestre_notizie"][0]]
        X_tr = {nw: np.hstack([oof[oi, None], extra("train", nw, usa_sent)[oi]]) for nw in finestre_v}
        X_va = {nw: np.hstack([pred_b["val"][:, None], extra("val", nw, usa_sent)]) for nw in finestre_v}
        y_tr = tr["y"][oi] - oof[oi]

        def obiettivo_lgbm(trial, finestre_v=finestre_v, X_tr=X_tr, X_va=X_va, y_tr=y_tr):
            p = {"news_window_days": trial.suggest_categorical("news_window_days", finestre_v),
                 "lgbm_n_estimators": trial.suggest_int("lgbm_n_estimators", 50, 1000),
                 "lgbm_lr": trial.suggest_float("lgbm_lr", 0.001, 0.1, log=True),
                 "lgbm_num_leaves": trial.suggest_int("lgbm_num_leaves", 4, 64),
                 "lgbm_max_depth": trial.suggest_int("lgbm_max_depth", 2, 15),
                 "lgbm_reg_alpha": trial.suggest_float("lgbm_reg_alpha", 1e-4, 1.0, log=True),
                 "lgbm_reg_lambda": trial.suggest_float("lgbm_reg_lambda", 1e-4, 1.0, log=True),
                 "lgbm_colsample": trial.suggest_float("lgbm_colsample", 0.6, 1.0),
                 "lgbm_min_child_samples": trial.suggest_int("lgbm_min_child_samples", 10, 100)}
            m = crea_lgbm(p).fit(X_tr[p["news_window_days"]], y_tr, categorical_feature=CAT_IDX)
            vp = pred_b["val"] + m.predict(X_va[p["news_window_days"]])
            return float(np.sqrt(np.mean((va["y"] - vp) ** 2)))

        studio_l = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
        studio_l.optimize(obiettivo_lgbm, n_trials=cfg["n_trials_lgbm"])
        bl = studio_l.best_params
        nw = bl["news_window_days"]
        lgbm = crea_lgbm(bl).fit(X_tr[nw], y_tr, categorical_feature=CAT_IDX)
        joblib.dump(lgbm, os.path.join(cartella, "modelli", f"lightgbm_{nome}.pkl"))
        secondo[nome] = {"val": pred_b["val"] + lgbm.predict(X_va[nw]),
                         "test": pred_b["test"] + lgbm.predict(np.hstack([pred_b["test"][:, None],
                                                                          extra("test", nw, usa_sent)])),
                         "params": bl}
        log.info(f"  LightGBM {nome}: RMSE validation {studio_l.best_value:.6f}")

    def log_vol(y_norm):
        return np.asarray(y_norm) * sd_y + mu_y

    previsioni, fattori_f = {}, {}
    for nome, lv, lt in [("har", har_log["val"], har_log["test"]),
                         ("bilstm", log_vol(pred_b["val"]), log_vol(pred_b["test"])),
                         ("integrato_senza_sentiment", log_vol(secondo["senza_sentiment"]["val"]),
                          log_vol(secondo["senza_sentiment"]["test"])),
                         ("integrato_completo", log_vol(secondo["completo"]["val"]),
                          log_vol(secondo["completo"]["test"]))]:
        f = float(np.mean(np.exp(va["y_log"] - lv)))
        previsioni[nome] = {"val": np.exp(lv) * f, "test": np.exp(lt) * f}
        fattori_f[nome] = f
    previsioni["naive"] = {s: D[s]["naive"] for s in ("val", "test")}
    previsioni["garch11"] = {s: g11_s[s]["garch11_5g"].values for s in ("val", "test")}

    for s in ("val", "test"):
        tabella = pd.DataFrame({"Date": D[s]["dates"], "reale": D[s]["rv_true"]})
        for m in MODELLI:
            tabella[m] = previsioni[m][s]
        tabella.to_csv(os.path.join(cartella, f"previsioni_{s}.csv"), index=False)

    def py(d):
        return {k: (v.item() if hasattr(v, "item") else v) for k, v in d.items()}
    with open(os.path.join(cartella, "parametri.json"), "w") as f:
        json.dump({"seed": seed, "bilstm_params": py(bp),
                   "lgbm_params": {n: py(secondo[n]["params"]) for n, _ in VERSIONI},
                   "fattore_f": fattori_f}, f, indent=2)
    shutil.rmtree(prove, ignore_errors=True)


def leggi_seed(cartella_modo):
    out = {}
    seeds = sorted(int(os.path.basename(d)[4:]) for d in glob.glob(os.path.join(cartella_modo, "seed*"))
                   if os.path.basename(d)[4:].isdigit())
    for s in seeds:
        d = os.path.join(cartella_modo, f"seed{s}")
        if os.path.exists(os.path.join(d, "previsioni_test.csv")):
            test = pd.read_csv(os.path.join(d, "previsioni_test.csv"), parse_dates=["Date"])
            val = pd.read_csv(os.path.join(d, "previsioni_val.csv"))
            g = {m: float(np.mean(val["reale"].values ** 2 / val[m].values ** 2)) for m in IN_LOG}
            test_var = test.copy()
            for m in IN_LOG:
                test_var[m] = test[m] * np.sqrt(g[m])
            out[s] = {"test": test, "test_var": test_var, "g": g, "cartella": d,
                      "parametri": json.load(open(os.path.join(d, "parametri.json")))}
    return out


def qlike(y, p):
    r = y ** 2 / p ** 2
    return r - np.log(r) - 1


def metriche(y, p, p_var):
    e = y - p
    return {"QLIKE": float(np.mean(qlike(y, p_var))), "RMSE": float(np.sqrt(np.mean(e ** 2))) * 100,
            "MAE": float(np.mean(np.abs(e))) * 100}


def diebold_mariano(d, cfg):
    h, ritardi = cfg["orizzonte"], cfg["ritardi_newey_west"]
    n, m = len(d), d.mean()
    dc = d - m
    var = np.mean(dc ** 2) + 2 * sum((1 - k / (ritardi + 1)) * np.mean(dc[k:] * dc[:-k])
                                     for k in range(1, ritardi + 1))
    stat = m / np.sqrt(var / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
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
    d = qlike(y, a) - qlike(y, b)
    dm, p = diebold_mariano(d, cfg)
    lo, hi = ic_bootstrap(d, cfg)
    base = qlike(y, b).mean()
    return {"Confronto": nome, "Variazione QLIKE %": round(d.mean() / base * 100, 2),
            "IC 95% inferiore %": round(lo / base * 100, 2), "IC 95% superiore %": round(hi / base * 100, 2),
            "Statistica DM": round(dm, 2), "p-value": round(p, 4)}


def uso_sentiment(run):
    lgbm = joblib.load(os.path.join(run["cartella"], "modelli", "lightgbm_completo.pkl"))
    gain = lgbm.booster_.feature_importance(importance_type="gain")
    split = lgbm.booster_.feature_importance(importance_type="split")
    return int(split[POS_SENT].sum()), float(gain[POS_SENT].sum() / gain.sum() * 100)


def grafico_previsioni(date, reale, completo, senza, cartella):
    os.makedirs(cartella, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(date, reale * 100, color="blue", lw=1.4, label="Valori Reali")
    ax.plot(date, senza * 100, color="green", lw=1.1, ls="-.", label="Previsioni senza sentiment")
    ax.plot(date, completo * 100, color="red", lw=1.1, ls="--", label="Previsioni completo")
    ax.set_ylabel("Volatilità realizzata a 5 giorni (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for est, dpi in (("png", 300), ("pdf", None)):
        fig.savefig(os.path.join(cartella, f"previsioni_media_volatilita_confronto.{est}"), dpi=dpi,
                    bbox_inches="tight")
    plt.close(fig)


def confronti(cfg):
    runs = leggi_seed(CARTELLA_MODO)
    seeds = sorted(runs)
    ref, refv = runs[seeds[0]]["test"], runs[seeds[0]]["test_var"]
    y = ref["reale"].values
    for s in seeds:
        if not (runs[s]["test"]["Date"].equals(ref["Date"]) and np.allclose(runs[s]["test"]["reale"], y)):
            sys.exit(f"Il test set del seed {s} è diverso da quello del seed {seeds[0]}.")
    tabelle = os.path.join(CARTELLA_MODO, "tabelle")
    os.makedirs(tabelle, exist_ok=True)

    righe = [{"Seed": s, "Modello": NOMI[m],
              **{k: round(v, 4) for k, v in metriche(y, runs[s]["test"][m].values,
                                                     runs[s]["test_var"][m].values).items()}}
             for s in seeds for m in APPRESI]
    per_seed = pd.DataFrame(righe)
    per_seed.to_csv(os.path.join(tabelle, "metriche_per_seed.csv"), index=False)

    media = {m: np.mean([runs[s]["test"][m].values for s in seeds], axis=0) for m in APPRESI}
    media_v = {m: np.mean([runs[s]["test_var"][m].values for s in seeds], axis=0) for m in APPRESI}
    for m in ("har", "garch11", "naive"):
        media[m], media_v[m] = ref[m].values, refv[m].values
    righe = [{"Modello": NOMI[m], **{k: round(v, 4) for k, v in metriche(y, media[m], media_v[m]).items()}}
             for m in APPRESI + ["har", "garch11", "naive"]]
    pd.DataFrame(righe).to_csv(os.path.join(tabelle, "metriche_previsione_media.csv"), index=False)

    c, s_, b = media_v["integrato_completo"], media_v["integrato_senza_sentiment"], media_v["bilstm"]
    h, g11, nv = media_v["har"], media_v["garch11"], media_v["naive"]
    righe = [confronto("Completo vs senza notizie", y, c, s_, cfg),
             confronto("Senza notizie vs BiLSTM", y, s_, b, cfg),
             confronto("Completo vs BiLSTM", y, c, b, cfg),
             confronto("BiLSTM vs GARCH(1,1)", y, b, g11, cfg),
             confronto("Senza notizie vs GARCH(1,1)", y, s_, g11, cfg),
             confronto("Completo vs GARCH(1,1)", y, c, g11, cfg),
             confronto("BiLSTM vs HAR", y, b, h, cfg),
             confronto("Senza notizie vs HAR", y, s_, h, cfg),
             confronto("Completo vs HAR", y, c, h, cfg),
             confronto("GARCH(1,1) vs HAR", y, g11, h, cfg),
             confronto("BiLSTM vs naive", y, b, nv, cfg),
             confronto("Senza notizie vs naive", y, s_, nv, cfg),
             confronto("Completo vs naive", y, c, nv, cfg)]
    pd.DataFrame(righe).to_csv(os.path.join(tabelle, "confronti.csv"), index=False)

    righe = []
    for s in seeds:
        q = {m: np.mean(qlike(y, runs[s]["test_var"][m].values)) for m in APPRESI}
        divisioni, quota = uso_sentiment(runs[s])
        righe.append({"Seed": s, "Divisioni sulle variabili di sentiment": divisioni,
                      "Quota della riduzione dell'errore %": round(quota, 2),
                      "Variazione QLIKE completo vs senza notizie %":
                          round((q["integrato_completo"] / q["integrato_senza_sentiment"] - 1) * 100, 2)})
    pd.DataFrame(righe).to_csv(os.path.join(tabelle, "uso_sentiment.csv"), index=False)

    pd.DataFrame([{"Modello": NOMI[m], **{f"f seed {s}": round(runs[s]["parametri"]["fattore_f"][m], 4)
                                          for s in seeds},
                   **{f"g seed {s}": round(runs[s]["g"][m], 4) for s in seeds}} for m in IN_LOG]
                 ).to_csv(os.path.join(tabelle, "fattori_correzione.csv"), index=False)

    grafico_previsioni(ref["Date"], y, media["integrato_completo"], media["integrato_senza_sentiment"],
                       os.path.join(CARTELLA_MODO, "grafici"))

    rf = leggi_seed(os.path.join(cfg["cartella_risultati"], "notizie_filtrate"))
    rnf = leggi_seed(os.path.join(cfg["cartella_risultati"], "notizie_non_filtrate"))
    comuni = sorted(set(rf) & set(rnf))
    if comuni:
        cf = np.mean([rf[s]["test_var"]["integrato_completo"].values for s in comuni], axis=0)
        cnf = np.mean([rnf[s]["test_var"]["integrato_completo"].values for s in comuni], axis=0)
        senza = np.mean([rf[s]["test_var"]["integrato_senza_sentiment"].values for s in comuni], axis=0)
        yf = rf[comuni[0]]["test"]["reale"].values
        righe = [confronto("Completo non filtrato vs senza notizie", yf, cnf, senza, cfg),
                 confronto("Completo filtrato vs completo non filtrato", yf, cf, cnf, cfg)]
        pd.DataFrame(righe).to_csv(os.path.join(cfg["cartella_risultati"], "confronti_notizie_non_filtrate.csv"),
                                   index=False)
        pd.DataFrame([{"Seed": s, "Quota della riduzione dell'errore % (non filtrate)": round(uso_sentiment(rnf[s])[1], 2)}
                      for s in comuni]).to_csv(os.path.join(cfg["cartella_risultati"],
                                                            "uso_sentiment_non_filtrate.csv"), index=False)
    log.info(f"Tabelle salvate in {tabelle}")


def main():
    cfg = CONFIG
    if cfg["notizie"] not in ("filtrate", "non_filtrate"):
        sys.exit("CONFIG['notizie'] deve essere 'filtrate' oppure 'non_filtrate'.")
    inizio = time.time()
    df = checkpoint("prezzi", lambda: carica_prezzi(cfg))
    feat = checkpoint("dati_volatilita", lambda: prepara_dati(df, cfg))
    garch = checkpoint("garch_adattivo", lambda: garch_adattivo(feat["log_returns"], cfg))
    g11 = checkpoint("garch11", lambda: garch11_cinque_giorni(feat["log_returns"], cfg))
    sent = checkpoint(f"sentiment_{cfg['notizie']}",
                      lambda: sentiment_giornaliero(cfg, pd.DatetimeIndex(feat["df_aligned"]["Date"].values)))

    seed = cfg["seed"]
    cartella = os.path.join(CARTELLA_MODO, f"seed{seed}")
    if cfg["riusa_risultati"] and os.path.exists(os.path.join(cartella, "previsioni_test.csv")):
        log.info(f"Seed {seed}: risultati già presenti, addestramento saltato")
    else:
        log.info(f"Seed {seed}: addestramento")
        addestra_seed(seed, feat, g11, garch, sent, cfg, cartella)

    confronti(cfg)
    log.info(f"Completato in {(time.time() - inizio) / 60:.1f} minuti")


if __name__ == "__main__":
    main()
