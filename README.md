# Modellazione integrata di serie storiche finanziarie e informazione testuale per la previsione

Codice della mia tesi di laurea magistrale in Data Science per le Strategie Aziendali (Università della Calabria).

Il lavoro verifica se l'informazione testuale migliora la previsione del prezzo di chiusura dell'indice S&P 500 del giorno successivo e della sua volatilità realizzata a cinque giorni. Il modello integrato è composto da una rete BiLSTM e da un LightGBM che ne corregge la previsione a partire dalle variabili di un GARCH adattivo e, nella versione completa, dalle variabili relative alle notizie.

## Contenuto

|File|Funzione|
|-|-|
|`fnspid_clean.py`|Prima fase della pulizia delle notizie di FNSPID|
|`filtro_notizie.py`|Filtro delle notizie: società presenti nell'S&P 500 alla data della notizia oppure temi macroeconomici e di mercato|
|`modello_prezzo.py`|Modello per il prezzo|
|`modello_volatilita.py`|Modello per la volatilità realizzata a cinque giorni|

Ciascuno dei due script dei modelli addestra le due versioni del modello integrato con il seed indicato in `CONFIG["seed"]` (42 per impostazione predefinita), calcola i confronti con i modelli di riferimento (test di Diebold e Mariano e intervalli di confidenza bootstrap) e produce le tabelle e i grafici della tesi.

Nella tesi i risultati sono ottenuti sulla media delle previsioni dei seed 42, 43 e 44. Per riprodurli occorre lanciare ciascuno script tre volte, cambiando ogni volta il valore di `CONFIG["seed"]`. Le tabelle vengono calcolate sulla media dei seed già addestrati, per cui coincidono con quelle della tesi solo dopo l'esecuzione con tutti e tre i seed.

## Dati

I dati non sono inclusi nel repository e vanno scaricati dalle fonti originali. Tutti i file vanno messi in una cartella `dati/` accanto agli script (oppure va indicato il percorso in `CONFIG["cartella_dati"]`).

|File|Fonte|Note|
|-|-|-|
|`S&P 500.csv`|[Investing.com, S&P 500 Dati Storici](https://it.investing.com/indices/us-spx-500-historical-data)|Dati giornalieri dal 4 gennaio 2010 al 29 dicembre 2023|
|`nasdaq_exteral_data.csv`|[FNSPID su Hugging Face](https://huggingface.co/datasets/Zihan1004/FNSPID)|Licenza CC BY-NC 4.0|
|`sp500_headlines_2008_2024.csv`|[S&P 500 with Financial News Headlines (2008–2024), Kaggle](https://www.kaggle.com/datasets/dyutidasmahaptra/s-and-p-500-with-financial-news-headlines-20082024)|Licenza CC BY-SA 4.0|
|`sp_500_historical_components.csv`|[hanshof/sp500_constituents](https://github.com/hanshof/sp500_constituents)|Composizione storica dell'indice, licenza MIT|

Il file dei prezzi deve contenere le colonne `Data`, `Ultimo`, `Apertura`, `Massimo` e `Minimo`. Gli script leggono sia il file così come viene scaricato dalla versione italiana di Investing.com (date nel formato `02.01.2024` e numeri nel formato `4.742,83`), sia il formato usato nella tesi (date nel formato `04012010` e numeri con il punto decimale). Il periodo viene comunque limitato al 2010–2023.

## Requisiti

Python 3 con le librerie `tensorflow`, `torch`, `transformers`, `lightgbm`, `optuna`, `arch`, `statsmodels`, `scikit-learn`, `scipy`, `pandas`, `numpy`, `matplotlib`, `joblib`, `tqdm` e `TA-Lib`. Le versioni utilizzate nella tesi sono indicate nel file `requirements.txt` (nella tesi PyTorch 2.7.1 è stato usato nella versione per CUDA 11.8; per l'installazione con GPU si vedano le istruzioni di [pytorch.org](https://pytorch.org)).

`TA-Lib` è l'unica libreria che può dare problemi di installazione, perché si appoggia a una libreria scritta in C. Conviene installarla dal terminale, nello stesso ambiente Python usato per gli script, con:

```
pip install TA-Lib
```

Se il comando non riesce, o se l'installazione dal gestore dei pacchetti dell'IDE si interrompe con un errore di compilazione:

* **Windows**: scaricare da [cgohlke/talib-build](https://github.com/cgohlke/talib-build/releases) il file `.whl` corrispondente alla propria versione di Python (ad esempio `cp312` per Python 3.12) e al sistema a 64 bit (`win_amd64`), e installarlo con `pip install <nome del file>.whl`;
* **macOS**: installare prima la libreria C con `brew install ta-lib`, poi `pip install TA-Lib`;
* **Linux**: installare prima la libreria C seguendo le istruzioni del [repository di TA-Lib](https://github.com/TA-Lib/ta-lib-python), poi `pip install TA-Lib`.

Per verificare che l'installazione sia andata a buon fine: `python -c "import talib; print(talib.__version__)"`.

## Procedura

**1. Prima fase della pulizia delle notizie di FNSPID**

```
python fnspid_clean.py --input dati/nasdaq_exteral_data.csv --output dati/news_clean.csv
```

Lo script mantiene le notizie pubblicate tra il 2010 e il 2023, con ticker e con un titolo che cita la società oppure contiene termini finanziari, ed elimina le notizie sportive e quelle duplicate. Il numero di notizie scartate in ogni passo è riportato in `report_pulizia.md`.

**2. Punteggi di FinBERT e risultati con le notizie non filtrate**

In entrambi gli script dei modelli si imposta `CONFIG["notizie"] = "non_filtrate"` e si lanciano gli script:

```
python modello_prezzo.py
python modello_volatilita.py
```

Se `dati/sentiment_scored.csv` non esiste, lo script assegna con FinBERT un punteggio a ciascuna notizia di `news_clean.csv` e dell'archivio Kaggle e lo salva in quel file, che viene poi riutilizzato da entrambi gli script.

Nella tesi, a questo punto, è stata svolta una seconda fase di pulizia manuale su `sentiment_scored.csv`, eliminando le notizie in lingue diverse dall'inglese e le notizie sportive non individuate nella prima fase. Questa fase non è contenuta negli script, per cui i risultati ottenuti senza di essa possono differire leggermente da quelli della tesi.

**3. Filtro delle notizie**

```
python filtro_notizie.py --news dati/news_clean.csv --punteggi dati/sentiment_scored.csv --kaggle dati/sp500_headlines_2008_2024.csv --componenti dati/sp_500_historical_components.csv --output dati/sentiment_scored_filtrato.csv
```

Una notizia di FNSPID viene mantenuta se la società a cui si riferisce faceva parte dell'S&P 500 alla data della notizia oppure se il titolo contiene termini di carattere macroeconomico o relativi al mercato nel suo complesso (l'elenco completo è nella variabile `MACRO`). Le notizie dell'archivio Kaggle non vengono filtrate.

**4. Risultati principali con le notizie filtrate**

In entrambi gli script si imposta `CONFIG["notizie"] = "filtrate"` e si lanciano di nuovo:

```
python modello_prezzo.py
python modello_volatilita.py
```

Per ottenere i risultati della tesi, i passi 2 e 4 vanno ripetuti con `CONFIG["seed"]` pari a 42, 43 e 44. Quando sono presenti i risultati di entrambe le versioni delle notizie, gli script calcolano anche i confronti tra notizie filtrate e non filtrate del Capitolo 6, sui seed presenti in entrambe.

## Risultati

Ogni script salva i risultati in `risultati_prezzo/` oppure `risultati_volatilita/`:

|Percorso|Contenuto|
|-|-|
|`checkpoint/`|Dati preparati, GARCH adattivo e sentiment giornaliero, riutilizzati nelle esecuzioni successive|
|`notizie_<versione>/seed<N>/`|Previsioni sul test set, modelli addestrati e iperparametri scelti (`parametri.json`) per ciascun seed|
|`notizie_<versione>/tabelle/`|Tabelle della tesi|
|`notizie_<versione>/grafici/`|Grafici della tesi|
|`confronti_notizie_non_filtrate.csv`|Confronti tra notizie filtrate e non filtrate|

## Riproducibilità

Gli addestramenti utilizzano seed fissi e le impostazioni che rendono deterministiche le operazioni di TensorFlow. I risultati coincidono con quelli della tesi solo utilizzando gli stessi dati e le stesse versioni delle librerie.

Nel modello per il prezzo il seed delle ottimizzazioni di Optuna e del LightGBM è fissato a 42 in tutte le ripetizioni (`CONFIG["seed_ottimizzazione"] = 42`), come nella tesi, per cui la variabilità tra i seed riflette soltanto l'addestramento della rete. Impostando `CONFIG["seed_ottimizzazione"] = None` anche questi elementi cambiano con il seed, come avviene nel modello per la volatilità.

Se i risultati del seed indicato sono già presenti, lo script non lo addestra di nuovo (`CONFIG["riusa_risultati"] = True`) e ricalcola soltanto le tabelle e i grafici.

## Licenza

© 2026 Francesco Giovanni Langè. Tutti i diritti riservati. Il codice è pubblicato a scopo di consultazione e verifica dei risultati della tesi.
