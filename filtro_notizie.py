import argparse
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

INIZIO, FINE = "2009-06-01", "2024-03-31"

MACRO = [
    r"fed", r"federal reserve", r"fomc", r"(jerome|fed's|fed chair|chairman) powell",
    r"powell (says|said|signals|warns|testimony|speech|remarks)", r"yellen", r"bernanke",
    r"central bank", r"ecb", r"interest rates?", r"rate (hike|hikes|cut|cuts|increase|decision)",
    r"inflation", r"cpi", r"ppi", r"consumer prices?", r"deflation",
    r"jobs report", r"nonfarm", r"payrolls?", r"unemployment", r"jobless claims",
    r"gdp", r"recession", r"economic growth", r"economy",
    r"treasur(y|ies)", r"bond yields?", r"10-year", r"yield curve",
    r"s&p 500", r"s&p500", r"dow jones", r"the dow", r"nasdaq composite", r"wall street",
    r"stock market", r"stock markets", r"equity markets?", r"global markets?",
    r"sell-?off", r"bear market", r"bull market", r"market (crash|correction|rally|turmoil)",
    r"vix", r"volatility index",
    r"tariffs?", r"trade war", r"trade deal", r"sanctions?", r"debt ceiling", r"shutdown",
    r"stimulus", r"fiscal", r"opec", r"oil prices?", r"crude",
    r"covid", r"coronavirus", r"pandemic", r"lockdown", r"brexit", r"geopolitic\w*",
    r"bank(ing)? crisis", r"financial crisis", r"default",
]
RE_MACRO = re.compile(r"\b(" + "|".join(MACRO) + r")\b", flags=re.IGNORECASE)


def chiave_testo(s):
    return s.astype(str).str.lower().str.strip().str[:200]


def normalizza_ticker(s):
    return s.astype(str).str.upper().str.strip().str.replace(".", "-", regex=False)


def solo_giorno(s):
    return pd.to_datetime(s, errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()


def carica_composizione(percorso):
    comp = pd.read_csv(percorso)
    comp["date"] = pd.to_datetime(comp["date"])
    comp = comp.sort_values("date").reset_index(drop=True)
    comp["set"] = comp["tickers"].apply(lambda x: frozenset(normalizza_ticker(pd.Series(x.split(","))).tolist()))
    return comp


def nell_indice(df, comp):
    pos = np.searchsorted(comp["date"].values, df["Date"].values, side="right") - 1
    insiemi = comp["set"].values
    return np.array([(p >= 0) and (t in insiemi[p]) for p, t in zip(pos, df["ticker"].values)])


def leggi_fnspid(percorso, comp):
    tenuti = []
    for blocco in pd.read_csv(percorso, usecols=["date_utc", "title", "ticker"], chunksize=500_000,
                              low_memory=False, on_bad_lines="skip"):
        blocco = blocco.rename(columns={"date_utc": "Date", "title": "text"})
        blocco["Date"] = solo_giorno(blocco["Date"])
        blocco = blocco.dropna(subset=["Date", "text"])
        blocco = blocco[(blocco["Date"] >= INIZIO) & (blocco["Date"] <= FINE)
                        & (blocco["text"].astype(str).str.len() > 10)]
        macro = blocco["text"].astype(str).str.contains(RE_MACRO, na=False)
        blocco["ticker"] = normalizza_ticker(blocco["ticker"].fillna(""))
        indice = nell_indice(blocco, comp) if len(blocco) else np.array([], dtype=bool)
        blocco["categoria"] = np.select([indice & macro, indice, macro], ["sp500+macro", "sp500", "macro"],
                                        default="")
        tenuti.append(blocco[blocco["categoria"] != ""][["Date", "text", "categoria", "ticker"]])
    out = pd.concat(tenuti, ignore_index=True)
    out["source"] = "FNSPID"
    return out


def main():
    ap = argparse.ArgumentParser(description="Filtro delle notizie: composizione storica dell'S&P 500 o temi macroeconomici")
    ap.add_argument("--news", default="news_clean.csv")
    ap.add_argument("--punteggi", default="sentiment_scored.csv")
    ap.add_argument("--kaggle", default="sp500_headlines_2008_2024.csv")
    ap.add_argument("--componenti", default="sp_500_historical_components.csv")
    ap.add_argument("--output", default="sentiment_scored_filtrato.csv")
    a = ap.parse_args()

    mancanti = [f for f in (a.news, a.punteggi, a.kaggle, a.componenti) if not os.path.exists(f)]
    if mancanti:
        sys.exit("File non trovati: " + ", ".join(mancanti))

    notizie = leggi_fnspid(a.news, carica_composizione(a.componenti))
    kg = pd.read_csv(a.kaggle, usecols=["Title", "Date"])
    kg = pd.DataFrame({"Date": solo_giorno(kg["Date"]), "text": kg["Title"].fillna("").str.strip().str[:512],
                       "categoria": "indice", "source": "Kaggle_SP500"})
    kg = kg[(kg["Date"] >= INIZIO) & (kg["Date"] <= FINE) & (kg["text"].str.len() > 10)]
    notizie = pd.concat([notizie, kg], ignore_index=True)

    notizie["_k"] = chiave_testo(notizie["text"])
    notizie = notizie.drop_duplicates(subset=["Date", "_k"]).reset_index(drop=True)

    sc = pd.read_csv(a.punteggi, usecols=["Date", "text", "finbert_score"])
    sc["Date"] = pd.to_datetime(sc["Date"], errors="coerce").dt.normalize()
    sc["_k"] = chiave_testo(sc["text"])
    sc = sc.dropna(subset=["Date"]).drop_duplicates(subset=["Date", "_k"])
    notizie = notizie.merge(sc[["Date", "_k", "finbert_score"]], on=["Date", "_k"], how="left")
    notizie = notizie[notizie["finbert_score"].notna()]

    notizie = notizie.drop(columns="_k").sort_values("Date").reset_index(drop=True)
    notizie[["Date", "text", "source", "finbert_score", "categoria", "ticker"]].to_csv(a.output, index=False)
    print(f"Salvate {len(notizie):,} notizie in {a.output}")
    print(notizie["categoria"].value_counts().to_string())


if __name__ == "__main__":
    main()
