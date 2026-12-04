"""
Transform_LPMC.py -- LARGE-SCALE MNL benchmark from the London Passenger Mode Choice dataset (LPMC; Hillel, Elshafie & Jin 2018, from the London Travel Demand Survey).

Run:  python3 Transform_LPMC.py
"""

import os
import urllib.request
import numpy as np
import pandas as pd

from LargeBench import emit

ROOT = os.path.dirname(os.path.abspath(__file__))
LPMC_URL = "https://transp-or.epfl.ch/data/lpmc.dat"
RAW = os.path.join(ROOT, "data_raw", "lpmc", "lpmc.dat")

POOL_CAP = 82_000         
MODE_COL = 'travel_mode'
DUR = {0: ['dur_walking'], 1: ['dur_cycling'],
       2: ['dur_pt_access', 'dur_pt_rail', 'dur_pt_bus', 'dur_pt_int'],
       3: ['dur_driving']}
COST = {0: [], 1: [], 2: ['cost_transit'],
        3: ['cost_driving_fuel', 'cost_driving_ccharge']}


def load_pool():
    if not os.path.exists(RAW):
        os.makedirs(os.path.dirname(RAW), exist_ok=True)
        print(f"Downloading LPMC from {LPMC_URL} ...")
        urllib.request.urlretrieve(LPMC_URL, RAW)
    df = pd.read_csv(RAW, sep='\t')
    need = {MODE_COL, *[c for v in DUR.values() for c in v],
            *[c for v in COST.values() for c in v]}
    missing = need - set(df.columns)
    if missing:
        raise KeyError(f"LPMC columns missing (verify schema): {sorted(missing)}")

    df = df[df[MODE_COL].isin([1, 2, 3, 4])].reset_index(drop=True)
    if len(df) > POOL_CAP:
        df = df.sample(POOL_CAP, random_state=0).reset_index(drop=True)

    P, J, K = len(df), 4, 5
    X = np.zeros((P, J, K), dtype=float)
    for j in range(1, 4):   
        X[:, j, j - 1] = 1.0
    for j in range(4):
        X[:, j, 3] = df[DUR[j]].sum(axis=1).to_numpy()         
        X[:, j, 4] = (df[COST[j]].sum(axis=1).to_numpy()
                      if COST[j] else 0.0)                      
    avail = np.ones((P, J), dtype=bool)          
    chosen = (df[MODE_COL].to_numpy() - 1).astype(int)
    return X, avail, chosen


if __name__ == "__main__":
    X, avail, chosen = load_pool()
    emit("LPMC", X, avail, chosen, ROOT)
    print("Done. LogitQR data in data/LPMC/ (run ExpConeSolver in ECP_LogitQR.py to solve).")
