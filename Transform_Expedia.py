"""
Transform_Expedia.py -- LARGE-SCALE LogitQR benchmark from the Expedia hotel-search data (ICDM 2013 "Personalize Expedia Hotel Searches").

DOWNLOAD (cannot be auto-fetched -- Kaggle requires an authenticated account):
  1. Create a free Kaggle account and open the competition
     "ICDM 2013: Personalize Expedia Hotel Searches"
     https://www.kaggle.com/c/expedia-personalized-sort
  2. Accept the rules, then download and unzip `train.csv` (~2 GB).
     CLI equivalent:
       kaggle competitions download -c expedia-personalized-sort
  3. Put it at the path in RAW below (or edit RAW).

Run:  python3 Transform_Expedia.py
"""

import os
import numpy as np
import pandas as pd

from LargeBench import emit

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data_raw", "expedia", "train.csv")

POOL_CAP = 30_000       
MIN_ALT, MAX_ALT = 5, 32   


ATTR_COLS = ['price_usd', 'prop_starrating', 'prop_review_score',
             'prop_location_score1', 'prop_location_score2',
             'prop_brand_bool', 'promotion_flag']


def load_pool():
    if not os.path.exists(RAW):
        raise FileNotFoundError(
            f"Expedia train.csv not found at {RAW}\n"
            "Download it from Kaggle (see this file's header) and place it there.")
    use = ['srch_id', 'booking_bool', 'position'] + ATTR_COLS
    df = pd.read_csv(RAW, usecols=lambda c: c in use)
    for c in ATTR_COLS:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)
    df['price_usd'] = df['price_usd'] / 100.0            

    g = df.groupby('srch_id')
    size = g['booking_bool'].transform('size')
    nbook = g['booking_bool'].transform('sum')
    df = df[(nbook == 1) & (size >= MIN_ALT) & (size <= MAX_ALT)]

    searches = list(df.groupby('srch_id'))
    if len(searches) > POOL_CAP:
        rng = np.random.default_rng(0)
        pick = set(rng.choice(len(searches), POOL_CAP, replace=False).tolist())
        searches = [s for k, s in enumerate(searches) if k in pick]

    P, J, K = len(searches), MAX_ALT, len(ATTR_COLS)
    X = np.zeros((P, J, K), dtype=float)
    avail = np.zeros((P, J), dtype=bool)
    chosen = np.zeros(P, dtype=int)
    for i, (_, s) in enumerate(searches):
        s = s.sort_values('position')           
        m = len(s)
        X[i, :m, :] = s[ATTR_COLS].to_numpy()
        avail[i, :m] = True
        booked = np.argmax(s['booking_bool'].to_numpy())
        chosen[i] = booked
    return X, avail, chosen


if __name__ == "__main__":
    X, avail, chosen = load_pool()
    emit("Expedia", X, avail, chosen, ROOT)
    print("Done. LogitQR data in data/Expedia/ (run ExpConeSolver in ECP_LogitQR.py to solve).")
