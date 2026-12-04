"""
Transform_NHTS.py -- LARGE-SCALE LogitQR benchmark from the 2017 U.S. National Household Travel Survey (NHTS).

DOWNLOAD (local file required):
  https://nhts.ornl.gov -> 2017 NHTS -> "Download the data" (CSV) -> unzip and take `trippub.csv`; place it at the RAW path below.

Run:  python3 Transform_NHTS.py
"""

import os
import numpy as np
import pandas as pd

from LargeBench import emit

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data_raw", "nhts", "trippub.csv")

POOL_CAP = 50_000
CAR = {3, 4, 5, 6}                  
TRANSIT = {11, 12, 13, 14, 15, 16}
COVARS = ['logdist', 'age', 'income', 'vehicles']


def mode_of(code):
    if code == 1:
        return 0
    if code == 2:
        return 1
    if code in CAR:
        return 2
    if code in TRANSIT:
        return 3
    return -1


def load_pool():
    if not os.path.exists(RAW):
        raise FileNotFoundError(
            f"NHTS trippub.csv not found at {RAW}\n"
            "Download the 2017 NHTS CSV from https://nhts.ornl.gov (see header).")
    use = ['TRPTRANS', 'TRPMILES', 'R_AGE', 'HHFAMINC', 'HHVEHCNT']
    df = pd.read_csv(RAW, usecols=lambda c: c in use)
    for c in use:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    df['mode'] = df['TRPTRANS'].map(mode_of)
    df = df[(df['mode'] >= 0) & (df['TRPMILES'] > 0) & (df['R_AGE'] > 0)
            & (df['HHFAMINC'] > 0) & (df['HHVEHCNT'] >= 0)].reset_index(drop=True)

    df['logdist'] = np.log1p(df['TRPMILES'])     
    df['age'] = df['R_AGE'] / 100.0
    df['income'] = df['HHFAMINC'] / 10.0     
    df['vehicles'] = df['HHVEHCNT'] / 5.0

    if len(df) > POOL_CAP:
        df = df.sample(POOL_CAP, random_state=0).reset_index(drop=True)

    P, J = len(df), 4
    K = 3 + len(COVARS) * 3                              
    X = np.zeros((P, J, K), dtype=float)
    for j in range(1, 4):                               
        X[:, j, j - 1] = 1.0
    cv = df[COVARS].to_numpy()                            
    for cc in range(len(COVARS)):
        for j in range(1, 4):                            
            X[:, j, 3 + cc * 3 + (j - 1)] = cv[:, cc]
    avail = np.ones((P, J), dtype=bool)
    chosen = df['mode'].to_numpy().astype(int)
    return X, avail, chosen


if __name__ == "__main__":
    X, avail, chosen = load_pool()
    emit("NHTS", X, avail, chosen, ROOT)
    print("Done. LogitQR data in data/NHTS/ (run ExpConeSolver in ECP_LogitQR.py to solve).")
