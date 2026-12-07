import argparse
import logging
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("fnspid_clean")

TESTI_SPURI = [
    r"\bthis is a test release\b",
    r"\btest release\b",
    r"^\s*test\s*$",
    r"^\s*(?:n/?a|none|null|nan)\s*$",
    r"\bplease ignore\b",
    r"\bdo not (?:distribute|publish)\b",
]

TERMINI_FINANZIARI = [
    "earnings", "revenue", "revenues", "eps", "guidance", "estimate", "estimates",
    "quarter", "quarterly", "q1", "q2", "q3", "q4", "fiscal", "profit", "loss", "margin", "sales",
    "dividend", "buyback", "repurchase", "stock split", "merger", "acquisition", "acquire", "acquires",
    "takeover", "spin-off", "ipo", "offering", "debt", "bond", "credit rating",
    "upgrade", "upgrades", "downgrade", "downgrades", "price target", "analyst", "analysts",
    "initiates", "reiterates", "maintains", "overweight", "underweight", "outperform", "underperform",
    "shares", "stock", "stocks", "equity", "investor", "investors", "sec filing", "filing", "10-k", "10-q", "8-k",
    "lawsuit", "settlement", "fda", "approval", "recall", "layoffs", "ceo", "cfo", "chairman",
    "market cap", "valuation", "52-week", "short interest", "volatility",
]

TERMINI_SPORTIVI = [
    "premier league", "champions league", "europa league", "fa cup", "carabao", "la liga", "serie a",
    "bundesliga", "nfl", "nba", "nhl", "mlb", "fixture", "line-up", "lineup", "starting xi",
    "match report", "full-time", "half-time", "transfer window", "kick-off", "kick off",
    "goalkeeper", "striker", "midfielder", "manager sacked", "red card", "yellow card",
    "world cup", "olympic", "playoff", "playoffs", "touchdown", "quarterback", "grand prix",
]

NON_LATINO = re.compile(
    r"[Ѐ-ӿԀ-ԯ֐-׿؀-ۿݐ-ݿऀ-ॿ฀-๿぀-ヿ㐀-䶿一-鿿가-힯]"
)

COLONNE = ["Date", "Article_title", "Stock_symbol"]
COLONNE_FACOLTATIVE = ["Publisher", "Url"]


def regex_parole(parole):
    escaped = sorted((re.escape(w) for w in parole), key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(escaped) + r")(?![A-Za-z0-9])", re.IGNORECASE)


def pulisci_titolo(s):
    s = s.fillna("").astype(str)
    s = s.str.replace(r"<[^>]+>", " ", regex=True)
    s = s.str.replace(r"&(amp|quot|#39|nbsp);", " ", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def quota_non_latina(s):
    lunghezze = s.str.len().replace(0, np.nan)
    return (s.str.count(NON_LATINO.pattern) / lunghezze).fillna(0.0)


def chiave(df):
    k = df["ticker"] + "|" + df["date_utc"].dt.strftime("%Y-%m-%d") + "|" + df["title"].str.lower()
    return pd.util.hash_pandas_object(k, index=False).to_numpy(dtype="uint64")


class Conteggi:
    def __init__(self):
        self.letti = 0
        self.scartati = Counter()
        self.ordine = []
        self.conservati = 0

    def scarta(self, motivo, n):
        if motivo not in self.ordine:
            self.ordine.append(motivo)
        self.scartati[motivo] += int(n)


def elabora_blocco(blocco, args, regex, visti, conteggi):
    conteggi.letti += len(blocco)
    df = pd.DataFrame({"date_raw": blocco["Date"],
                       "ticker": blocco["Stock_symbol"].fillna("").astype(str).str.strip().str.upper(),
                       "title": pulisci_titolo(blocco["Article_title"])})
    for col in COLONNE_FACOLTATIVE:
        if col in blocco.columns:
            df[col.lower()] = blocco[col]

    def tieni(maschera, motivo):
        nonlocal df
        if (~maschera).any():
            conteggi.scarta(motivo, int((~maschera).sum()))
            df = df[maschera]

    df["date_utc"] = pd.to_datetime(df["date_raw"], utc=True, errors="coerce")
    df = df.drop(columns="date_raw")
    tieni(df["date_utc"].notna(), "data mancante o non valida")
    tieni(df["date_utc"] >= pd.Timestamp(args.start, tz="UTC"), "data prima dell'inizio periodo")
    tieni(df["date_utc"] < pd.Timestamp(args.end, tz="UTC") + pd.Timedelta(days=1), "data dopo la fine periodo")
    tieni(df["title"].str.len() >= 12, "titolo mancante o troppo corto")
    tieni(df["ticker"].ne(""), "ticker mancante")
    tieni(~df["title"].str.contains(regex["spuri"]), "testo spurio")
    tieni(quota_non_latina(df["title"]) <= 0.2, "alfabeto non latino")

    if not df.empty:
        finanza = df["title"].str.contains(regex["finanza"])
        sport = df["title"].str.contains(regex["sport"])
        tieni(~(sport & ~finanza), "contenuto sportivo")
    if not df.empty:
        cita_societa = pd.Series(
            [bool(re.search(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", ti)) if len(t) >= 3 else False
             for t, ti in zip(df["ticker"], df["title"])], index=df.index)
        tieni(cita_societa | df["title"].str.contains(regex["finanza"]),
              "titolo non rilevante (senza società né termini finanziari)")
    if not df.empty:
        h = chiave(df)
        doppio = pd.Series(h).duplicated().to_numpy() | np.fromiter((x in visti for x in h), dtype=bool, count=len(h))
        visti.update(h[~doppio].tolist())
        tieni(pd.Series(~doppio, index=df.index), "duplicato (stesso ticker, giorno e titolo)")
    return df


def scrivi_report(args, conteggi, risultato):
    righe = ["# Report di pulizia FNSPID", "",
             f"- File di input: `{args.input}`", f"- Periodo: {args.start} → {args.end}", "",
             "| Passo | Notizie scartate | % sul totale letto |", "|---|---:|---:|"]
    for motivo in conteggi.ordine:
        n = conteggi.scartati[motivo]
        righe.append(f"| {motivo} | {n:,} | {100 * n / max(conteggi.letti, 1):.2f}% |")
    righe += ["", f"**Lette: {conteggi.letti:,} — Conservate: {conteggi.conservati:,}**", "",
              "| Anno | Notizie |", "|---|---:|"]
    righe += [f"| {a} | {n:,} |" for a, n in risultato["date_utc"].dt.year.value_counts().sort_index().items()]
    Path(args.report).write_text("\n".join(righe) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Prima fase della pulizia delle notizie di FNSPID")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="news_clean.csv")
    p.add_argument("--report", default="report_pulizia.md")
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default="2023-12-31")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    regex = {"spuri": re.compile("|".join(TESTI_SPURI), re.IGNORECASE),
             "finanza": regex_parole(TERMINI_FINANZIARI), "sport": regex_parole(TERMINI_SPORTIVI)}
    intestazione = pd.read_csv(args.input, nrows=0).columns.tolist()
    mancanti = [c for c in COLONNE if c not in intestazione]
    if mancanti:
        sys.exit(f"Colonne mancanti nel file: {mancanti}")
    usecols = COLONNE + [c for c in COLONNE_FACOLTATIVE if c in intestazione]

    conteggi, visti, tenuti, t0 = Conteggi(), set(), [], time.time()
    lettore = pd.read_csv(args.input, usecols=usecols, dtype=str, chunksize=200_000,
                          on_bad_lines="skip", encoding_errors="replace")
    for i, blocco in enumerate(lettore, 1):
        tenuti.append(elabora_blocco(blocco, args, regex, visti, conteggi))
        log.info(f"blocco {i}: lette {conteggi.letti:,}, conservate {sum(len(t) for t in tenuti):,}, "
                 f"{time.time() - t0:.0f} s")

    risultato = pd.concat(tenuti, ignore_index=True).sort_values(["ticker", "date_utc"]).reset_index(drop=True)
    prime = ["date_utc", "ticker", "title"]
    risultato = risultato[prime + [c for c in risultato.columns if c not in prime]]
    conteggi.conservati = len(risultato)
    risultato.to_csv(args.output, index=False, encoding="utf-8")
    scrivi_report(args, conteggi, risultato)
    log.info(f"Salvate {conteggi.conservati:,} notizie in {args.output}")


if __name__ == "__main__":
    main()
