# UCL Fantasy Predictor ⚽

Model koji za svako kolo **UEFA Champions League Fantasy** igre procjenjuje **expected points (xPts)** svakog igrača i ispisuje najbolje izbore, ukupno i po pozicijama.

Ideja nije pogoditi tačan broj bodova (fantasy bodovi su jako "šumoviti"), nego dobiti **bolju rang listu** igrača od jednostavnog biranja po formi.

---

## Kako model radi

Za svakog igrača model ne predviđa bodove direktno, nego vjerovatnoće događaja koji donose bodove, pa ih pretvara u bodove po pravilima igre:

```
xPts = bodovi za nastup
     + očekivani golovi × bodovi za gol (po poziciji)
     + očekivane asistencije × 3
     + P(clean sheet) × bodovi za clean sheet
     + osvojene lopte, odbrane, igrač utakmice
     − primljeni golovi, kartoni
```

### 1. Jačina timova
- Početna procjena dolazi iz **ručnog rejtinga timova** (`data/team_ratings.csv`, skala 1–100).
- Procjena se kombinuje sa **stvarnim rezultatima u UCL-u**. Na početku sezone rejting nosi većinu težine, a kako se kola igraju, stvarni rezultati ga postepeno preuzimaju.
- Faktori napada i odbrane su ograničeni da male uzorke (2–3 kola) ne pretvore u ekstremne vrijednosti.

### 2. Očekivani golovi utakmice
```
golovi tima = prosjek lige × napad tima × odbrana protivnika × domaći teren
P(clean sheet) = e^(−očekivani golovi protivnika)     (Poissonova raspodjela)
```

### 3. Udio igrača u golovima tima
Očekivani golovi igrača = **očekivani golovi tima × udio igrača u golovima tima**.

Udio se računa iz stope po 90 minuta i očekivanih minuta svih igrača tima. Stopa kombinuje tri izvora:
- statistiku iz UCL Fantasy igre (ove sezone),
- **xG i xA iz domaće lige** (Understat, top 5 liga), koji su mnogo stabilniji od stvarnih golova,
- prosjek pozicije, kao "ublažavanje" za igrače s malo minuta.

### 4. Minute i dostupnost
Očekivane minute dolaze iz prosjeka minuta (UCL + liga) i statusa dostupnosti iz igre (*In contention*, *Unlikely to start*, povrede).

---

## Izvori podataka

| Izvor | Šta daje | Kako se skida |
|---|---|---|
| UCL Fantasy (`players_90_en_3.json`) | igrači, cijene, pozicije, bodovi, statistika, sljedeći protivnik, dostupnost | ručno iz browsera (vidi ispod) |
| [Understat](https://understat.com) | xG, xA, minute u domaćoj ligi (EPL, La Liga, Bundesliga, Serie A, Ligue 1) | automatski, paket `understatapi` |
| `data/team_ratings.csv` | ručna procjena jačine 36 timova | ručno |

---

## Struktura projekta

```
├── data/
│   ├── raw/                     # sirovi podaci (nije na GitHubu)
│   ├── processed/               # očišćene tabele i predikcije
│   └── team_ratings.csv         # ručni rejting timova
├── src/
│   ├── fetch.py                 # učitavanje UCL Fantasy JSON-a
│   ├── clean.py                 # JSON -> tabela igrača
│   ├── understat_fetch.py       # xG/xA iz domaćih liga
│   ├── match_players.py         # spajanje UCL i Understat igrača po imenu
│   ├── make_ratings_template.py # šablon za rejting timova
│   ├── model.py                 # xPts model
│   └── predict.py               # top 10 i predikcije po kolu
├── app.py                       # Streamlit aplikacija (u izradi)
└── requirements.txt
```

---

## Pokretanje

### Instalacija
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### Prije svakog kola

**1. Skini podatke iz UCL Fantasy igre**

UEFA blokira automatske zahtjeve, pa se ovaj korak radi ručno:
1. Otvori UCL Fantasy u Chromeu, `Ctrl + Shift + I` → **Network** → **Fetch/XHR**
2. Osvježi stranicu i nađi zahtjev `players_..._en_....json`
3. Otvori njegov URL u novom tabu i sačuvaj ga (`Ctrl + S`) kao `data/raw/players.json`

**2. Pokreni pipeline**
```bash
python src/clean.py             # očisti UCL podatke
python src/understat_fetch.py   # skini xG/xA iz liga
python src/match_players.py     # spoji igrače
python src/predict.py           # izračunaj xPts
```

`predict.py` ispisuje:
- top 10 igrača po xPts
- najbolje po pozicijama (GK, DEF, MID, FWD)
- razlaganje xPts po kategorijama (golovi, asistencije, clean sheet…)
- očekivane golove svake utakmice, kao provjeru realnosti modela

i čuva:
- `data/processed/predictions.csv`: sve kolone, za analizu
- `data/processed/predictions_mdN.csv`: kratka lista za kolo N, za kasniju evaluaciju

### Rejting timova
Na početku sezone:
```bash
python src/make_ratings_template.py
```
pa u `data/team_ratings.csv` upiši rejting 1–100 za svaki tim. Ažuriraj ga kad se desi nešto bitno (povreda ključnog igrača, promjena trenera).

---

## Glavni parametri (`src/model.py`)

| Parametar | Značenje |
|---|---|
| `PTS` | pravila bodovanja UCL Fantasy igre |
| `LEAGUE_AVG` | dugoročni prosjek golova po timu po utakmici |
| `RATING_SPREAD` | koliko ručni rejting razdvaja jake i slabe timove |
| `K_TEAM` | koliko "utakmica" vrijedi ručni rejting u odnosu na stvarne rezultate |
| `K_PLAYER`, `K_NO_LEAGUE` | jačina ublažavanja stope igrača prema prosjeku pozicije |
| `LEAGUE_WEIGHT` | težina minute u domaćoj ligi u odnosu na minutu u UCL-u |

---

## Ograničenja

- Understat pokriva samo top 5 liga, pa za igrače iz Portugala, Holandije, Belgije, Turske itd. model ima manje podataka.
- Ručni rejting timova je subjektivan.
- Model ne zna za najave sastava i rotaciju prije same utakmice.
- UCL Fantasy podaci se skidaju ručno jer UEFA blokira skripte.

---

## Plan razvoja

- [x] Čišćenje UCL Fantasy podataka
- [x] Prvi xPts model
- [x] Ručni rejting timova
- [x] xG/xA iz domaćih liga (Understat)
- [x] Kalibracija modela preko očekivanih golova po utakmici
- [ ] Backtest: poređenje predikcija sa stvarnim bodovima po kolu
- [ ] Streamlit aplikacija s filterima (pozicija, cijena)
- [ ] Automatsko pokretanje preko GitHub Actions
- [ ] ML model (LightGBM) kad bude dovoljno podataka

---

## Autor

Bakir Bašić, student Data Science and Artificial Intelligence, Elektrotehnički fakultet Sarajevo
