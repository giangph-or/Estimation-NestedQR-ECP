"""
End-to-end specification selection: NEST STRUCTURE first, then ATTRIBUTES.

Stage 1 (nest scan)
-----------------------------------------
For every dataset, enumerate EVERY nest structure (all partitions of the alternatives into 2 or 3 nests -- the regime the B&B targets)
and score each on the full sample: lambda-hat(s), LR against the no-nest model, boundary-corrected p, and the score-test direction. 

Anti-nested structures are dropped; each survivor gets a Verdict (PASS / GOOD / MARGINAL / WEAK / BOUNDARY / NULL).
The winner is chosen on full-sample likelihood-ratio evidence: the admissible structure with the largest LR; ties (within 2) break toward fewer nests.

Stage 2 (attribute drop, with the Stage-1 nest FIXED)
-----------------------------------------------------
An attribute is dropped when it is statistically UNNECESSARY: Wald |t| < 1.96 in the full-spec LogitQR, i.e. an estimation-variance liability rather than a real predictor.
Every attribute is also reported with its own-LR (marginal contribution to the full-spec fit) and its injection
    
    J_a = beta_a^2 * ( mean within-nest Cov(x_a) - mean cross-nest Cov(x_a) ),

which says where its variation sits relative to the nest:
-   J_a > 0 means it varies coherently WITHIN the nest (dropping it would push that structure into the error term and lower lambda)
-   J_a ~ 0 means no within-vs-cross contrast (e.g. an individual-specific attribute)
-   J_a < 0 means it discriminates ACROSS nests.

Outputs
-------
  nest_structure.csv            every surviving dataset x structure (Stage 1)
  attribute_drop_analysis.csv   per-attribute evidence under the winning nest
  nest_attribute_selection.csv  FINAL: one row per dataset, nest + attributes

Run:  python3 AttributeDrop.py
      python3 AttributeDrop.py -d Fishing Mode
"""

import csv
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import chi2

RD = "https://vincentarelbundock.github.io/Rdatasets/csv/Ecdat"
HERE = os.path.dirname(os.path.abspath(__file__))

MAX_NESTS = 3

NEST_CSV = os.path.join(HERE, "nest_structure.csv")
ATTR_CSV = os.path.join(HERE, "attribute_drop_analysis.csv")
FINAL_CSV = os.path.join(HERE, "nest_attribute_selection.csv")

# ==========================================================================
#  shared: loaders, design matrix, estimation, score test, nest enumeration
# ==========================================================================
def _pack(name, alts, chosen, attrs):
    return dict(name=name, alts=alts, chosen=np.asarray(chosen, int),
                attrs=attrs, J=len(alts), N=len(chosen))


def load_optima():
    df = pd.read_csv("https://raw.githubusercontent.com/mncosta/"
                     "biogeme_tutorial/master/Data/optima.dat", sep='\t')
    df = df[df['Choice'] != -1].reset_index(drop=True)
    N = len(df)
    z = np.zeros(N)
    attrs = {
        'TIME': np.column_stack([df['TimePT'], df['TimeCar'], z]) / 100.0,
        'COST': np.column_stack([df['MarginalCostPT'], df['CostCarCHF'], z]) / 100.0,
        'DIST': np.column_stack([z, z, df['distance_km']]) / 100.0,
    }
    return _pack("Optima", ['PT', 'Car', 'SM'], df['Choice'].to_numpy(), attrs)


def load_swissmetro():
    df = pd.read_csv("https://raw.githubusercontent.com/timothyb0912/pylogit/"
                     "master/examples/data/swissmetro.dat", sep='\t')
    df = df[df['PURPOSE'].isin([1, 3]) & (df['CHOICE'] != 0)]
    df = df[(df['TRAIN_AV'] == 1) & (df['SM_AV'] == 1) & (df['CAR_AV'] == 1)]
    df = df.reset_index(drop=True)
    ga0 = (df['GA'] == 0).to_numpy()
    attrs = {
        'TIME': np.column_stack([df['TRAIN_TT'], df['SM_TT'], df['CAR_TT']]) / 100.0,
        'COST': np.column_stack([df['TRAIN_CO'] * ga0, df['SM_CO'] * ga0,
                                 df['CAR_CO']]) / 100.0,
    }
    return _pack("SwissMetro", ['Train', 'SM', 'Car'],
                 df['CHOICE'].to_numpy() - 1, attrs)


def load_cracker():
    df = pd.read_csv(f"{RD}/Cracker.csv", index_col=0)
    df.columns = [c.replace('.', '_') for c in df.columns]
    br = ['sunshine', 'kleebler', 'nabisco', 'private']
    attrs = {
        'PRICE': np.column_stack([df[f'price_{b}'] for b in br]) / 100.0,
        'DISP':  np.column_stack([df[f'disp_{b}'] for b in br]),
        'FEAT':  np.column_stack([df[f'feat_{b}'] for b in br]),
    }
    ch = df['choice'].map({b: i for i, b in enumerate(br)}).to_numpy()
    return _pack("Cracker", br, ch, attrs)


def load_modecanada():
    df = pd.read_csv("https://raw.githubusercontent.com/gsbDBI/torch-choice/"
                     "main/tutorials/public_datasets/ModeCanada.csv")
    df = df[df['noalt'] == 4].copy()
    df.sort_values(['case', 'alt'], inplace=True)
    dc = df[df['choice'] == 1][['case', 'alt']].copy()
    dc['CH'] = dc['alt'].map({'air': 0, 'train': 1, 'bus': 2, 'car': 3})
    piv = df.pivot(index='case', columns='alt',
                   values=['cost', 'ivt', 'ovt', 'freq'])
    piv.columns = [f"{p}_{s}" for p, s in piv.columns]
    full = piv.join(dc.set_index('case')['CH']).reset_index(drop=True)
    modes = ['air', 'train', 'bus', 'car']
    attrs = {a.upper(): np.column_stack([full[f'{a}_{m}'] for m in modes]) / 100.0
             for a in ('cost', 'ivt', 'ovt', 'freq')}
    return _pack("ModeCanada", modes, full['CH'].to_numpy(), attrs)


def load_heating():
    df = pd.read_csv(f"{RD}/Heating.csv", index_col=0)
    df.columns = [c.replace('.', '_') for c in df.columns]
    alts = ['gc', 'gr', 'ec', 'er', 'hp']
    attrs = {
        'IC': np.column_stack([df[f'ic_{a}'] for a in alts]) / 100.0,
        'OC': np.column_stack([df[f'oc_{a}'] for a in alts]) / 100.0,
    }
    ch = df['depvar'].map({a: i for i, a in enumerate(alts)}).to_numpy()
    return _pack("Heating", alts, ch, attrs)


def load_fishing():
    df = pd.read_csv(f"{RD}/Fishing.csv", index_col=0)
    alts = ['beach', 'pier', 'boat', 'charter']
    attrs = {
        'PRICE': np.column_stack([df[f'p{a}'] for a in alts]) / 100.0,
        'CATCH': np.column_stack([df[f'c{a}'] for a in alts]),
    }
    ch = df['mode'].map({a: i for i, a in enumerate(alts)}).to_numpy()
    return _pack("Fishing", alts, ch, attrs)


def load_yogurt():
    df = pd.read_csv(f"{RD}/Yogurt.csv", index_col=0)
    df.columns = [c.replace('.', '_') for c in df.columns]
    alts = ['dannon', 'weight', 'yoplait', 'hiland']
    attrs = {
        'PRICE': np.column_stack([df[f'price_{a}'] for a in alts]),
        'FEAT':  np.column_stack([df[f'feat_{a}'] for a in alts]),
    }
    ch = df['choice'].map({a: i for i, a in enumerate(alts)}).to_numpy()
    return _pack("Yogurt", alts, ch, attrs)


def load_mode():
    df = pd.read_csv(f"{RD}/Mode.csv", index_col=0)
    df.columns = [c.replace('.', '_') for c in df.columns]
    alts = ['car', 'carpool', 'bus', 'rail']
    attrs = {
        'COST': np.column_stack([df[f'cost_{a}'] for a in alts]),
        'TIME': np.column_stack([df[f'time_{a}'] for a in alts]) / 10.0,
    }
    ch = df['choice'].map({a: i for i, a in enumerate(alts)}).to_numpy()
    return _pack("Mode", alts, ch, attrs)


LOADERS = (load_optima, load_swissmetro, load_cracker, load_modecanada,
           load_heating, load_fishing, load_yogurt, load_mode)

# ==========================================================================
#  design matrix and estimation
# ==========================================================================
def build_X(d, subset):
    N, J = d['N'], d['J']
    X = np.zeros((N, J, len(subset)))
    for s, a in enumerate(subset):
        X[:, :, s] = d['attrs'][a]
    return X


def fit_mnl(X, chosen):
    N, _, K = X.shape
    ar = np.arange(N)

    def ll(b):
        U = X @ b
        return np.sum(U[ar, chosen] - logsumexp(U, axis=1))

    r = minimize(lambda b: -ll(b), np.zeros(K), method='L-BFGS-B')
    return -r.fun, r.x


def fit_nl(X, chosen, partition, lam_bounds=(1e-3, 1.0), starts=(1.0, 0.4)):
    ll, nlam = nl_ll_factory(X, chosen, partition)
    K = X.shape[2]
    best = None
    for l0 in starts:
        r = minimize(lambda x: -ll(x), list(np.zeros(K)) + [l0] * nlam,
                     method='L-BFGS-B',
                     bounds=[(-30, 30)] * K + [lam_bounds] * nlam)
        if best is None or r.fun < best.fun:
            best = r
    return -best.fun, best.x, ll, nlam


def part_label(p, alts):
    if p is None:
        return "MNL (no nest)"
    return " | ".join("{" + ",".join(alts[a] for a in g) + "}" for g in p)


def nl_ll_factory(X, chosen, partition):
    N, J, K = X.shape
    ar = np.arange(N)
    L = len(partition)
    nm = np.zeros((L, J), bool)
    in_nest = np.zeros(J, int)
    for l, g in enumerate(partition):
        for j in g:
            nm[l, j] = True
            in_nest[j] = l
    multi = [l for l, g in enumerate(partition) if len(g) > 1]

    def ll(params):
        b = params[:K]
        lam = np.ones(L)
        for i, l in enumerate(multi):
            lam[l] = params[K + i]
        U = X @ b
        I = np.empty((N, L))
        for l in range(L):
            I[:, l] = logsumexp(np.where(nm[l][None, :], U, -np.inf) / lam[l], axis=1)
        ld = logsumexp(I * lam[None, :], axis=1)
        nc = in_nest[chosen]
        lc = lam[nc]
        return np.sum((lc - 1) * I[ar, nc] + U[ar, chosen] / lc - ld)

    return ll, len(multi)


def hessian_se(ll, xopt):
    # Standard errors from the central finite-difference Hessian of -ll
    n = len(xopt)
    H = np.zeros((n, n))
    h = 1e-4 * np.maximum(1.0, np.abs(xopt))
    f0 = ll(xopt)
    for i in range(n):
        for j in range(i, n):
            xpp = xopt.copy(); xpp[i] += h[i]; xpp[j] += h[j]
            xpm = xopt.copy(); xpm[i] += h[i]; xpm[j] -= h[j]
            xmp = xopt.copy(); xmp[i] -= h[i]; xmp[j] += h[j]
            xmm = xopt.copy(); xmm[i] -= h[i]; xmm[j] -= h[j]
            H[i, j] = H[j, i] = -(ll(xpp) - ll(xpm) - ll(xmp) + ll(xmm)) / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.maximum(np.diag(cov), 0))
    except np.linalg.LinAlgError:
        se = np.full(n, np.nan)
    return se


def boundary_p(LR, n_lam):
    # Boundary-corrected LR p-value for H0: all lambdas = 1
    if LR <= 0:
        return 1.0
    if n_lam == 1:
        return 0.5 * chi2.sf(LR, 1)
    return 0.5 * chi2.sf(LR, 1) + 0.25 * chi2.sf(LR, 2)


# --------------------------------------------------------------------------
# dataset loaders
# --------------------------------------------------------------------------
def num_grad(f, x, h=1e-5):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def num_hess(f, x, h=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n); e[i] = h
        gp = num_grad(f, x + e, h)
        gm = num_grad(f, x - e, h)
        H[i] = (gp - gm) / (2 * h)
    return 0.5 * (H + H.T)


def score_test(d, part):
    # LM test of the nest at lambda = 1, evaluated at the MNL estimates
    attr_names = list(d['attrs'].keys())
    X = build_X(d, attr_names)
    ll_mnl, bm = fit_mnl(X, d['chosen'])
    llfn, nlam = nl_ll_factory(X, d['chosen'], part)
    x0 = np.concatenate([bm, np.ones(nlam)])
    s = num_grad(llfn, x0)
    I = -num_hess(llfn, x0)
    # Project the numerical information matrix to positive-definite (eigenvalue floor)
    w, V = np.linalg.eigh(I)
    floor = max(1e-8, 1e-8 * w.max())
    clipped = bool(np.any(w < floor))
    w = np.maximum(w, floor)
    I_psd = (V * w) @ V.T
    LM = float(s @ np.linalg.solve(I_psd, s))
    s_lam = s[-nlam:]
    nest_consistent = bool(np.all(s_lam < 0))
    if nlam == 1:
        p = 0.5 * chi2.sf(LM, 1) if nest_consistent else 1.0
    else:
        p = chi2.sf(LM, nlam) if nest_consistent else 1.0

    # confirmation: LR and lambda-hat
    ll_nl, xnl, llfree, _ = fit_nl(X, d['chosen'], part, starts=(1.0, 0.5, 0.2))
    LR = 2 * (ll_nl - ll_mnl)
    se = hessian_se(llfree, xnl)[-nlam:]
    lam = xnl[-nlam:]
    return dict(LM=LM, s_lam=s_lam, consistent=nest_consistent, p_LM=p,
                LR=LR, p_LR=boundary_p(LR, nlam), lam=lam, se=se,
                ll_nl=ll_nl, ll_mnl=ll_mnl, nlam=nlam, clipped=clipped)

# ==========================================================================
#  nest verdict
# ==========================================================================
def all_nest_structures(J, max_nests=MAX_NESTS):
    alts = list(range(J))
    seen, out = set(), []

    def add(blocks):
        key = frozenset(frozenset(b) for b in blocks)
        if key in seen or max(len(b) for b in blocks) < 2:
            return
        seen.add(key)
        out.append([sorted(b) for b in blocks])

    # 2-block partitions
    for r in range(1, J):
        for g in combinations(alts, r):
            g2 = [a for a in alts if a not in g]
            add([list(g), g2])
    # 3-block partitions
    if max_nests >= 3:
        for r1 in range(1, J - 1):
            for b1 in combinations(alts, r1):
                rest = [a for a in alts if a not in b1]
                for r2 in range(1, len(rest)):
                    for b2 in combinations(rest, r2):
                        b3 = [a for a in rest if a not in b2]
                        if b3:
                            add([list(b1), list(b2), b3])
    # sort: fewer nests first, then larger leading nest -- stable, readable
    out.sort(key=lambda p: (len(p), [-len(b) for b in p]))
    return out


NEST_FIELDS = ["Dataset", "Structure", "N_Nests",
               "LR_Full", "p_LR", "Nesting_Consistent", "Verdict"]


def verdict(lam, consistent, p_LR):
    if consistent is not True:
        return None
    vals = [v for v in lam if v == v]                 
    active = [v for v in vals if v < 0.98] 
    if not active:
        return "NULL"
    if any(v < 0.05 for v in active):
        return "BOUNDARY"
    if not (p_LR == p_LR): 
        return "WEAK"
    if p_LR < 1e-3:
        return "PASS"
    if p_LR < 1e-2:
        return "GOOD"
    if p_LR < 0.05:
        return "MARGINAL"
    return "WEAK"

# ==========================================================================
#  Stage 1 driver: scan every structure, pick the winner
# ==========================================================================
def scan_nests(d, writer=None, verbose=True):
    name, alts = d['name'], d['alts']
    structures = all_nest_structures(d['J'])
    if verbose:
        print(f"\n{'='*88}")
        print(f"{name}  (N={d['N']}, spec {'+'.join(d['attrs'])})"
              f"  -- {len(structures)} structures")
        print(f"{'='*88}")

    rows, cand = [], []
    for part in structures:
        nlam = sum(1 for g in part if len(g) > 1)
        try:
            r = score_test(d, part)
            lam, LR, pLR, consistent = r['lam'], r['LR'], r['p_LR'], r['consistent']
        except Exception:
            lam = np.full(nlam, np.nan)
            LR, pLR, consistent = np.nan, np.nan, None

        vd = verdict(lam, consistent, pLR)
        if vd is None:
            continue

        row = {
            "Dataset": name,
            "Structure": part_label(part, alts),
            "N_Nests": len(part),
            "LR_Full": f"{LR:.3f}",
            "p_LR": f"{pLR:.3g}",
            "Nesting_Consistent": consistent,
            "Verdict": vd,
        }
        rows.append(row)
        if writer is not None:
            writer.writerow(row)
        if verbose:
            print(f"[{vd:<8}] {row['Structure']:<48} | "
                  f"LR: {row['LR_Full']:>8} | p: {row['p_LR']:>7}")

        # admissible for selection: a real, interior, identified nest
        if vd not in ("NULL", "BOUNDARY") and pLR == pLR:
            cand.append(dict(part=part, p=pLR, lr=LR, nnests=len(part), row=row))

    if not cand:
        return rows, None, None

    top = max(cand, key=lambda c: c['lr'])
    tied = [c for c in cand if top['lr'] - c['lr'] < 2.0]
    win = min(tied, key=lambda c: (c['nnests'], -c['lr']))
    return rows, win['part'], win['row']


# ==========================================================================
#  Stage 2: attribute evidence under the fixed nest
# ==========================================================================
def mnl_ll_fn(X, chosen):
    ar = np.arange(len(chosen))

    def ll(b):
        U = X @ b
        return float(np.sum(U[ar, chosen] - logsumexp(U, axis=1)))
    return ll


def injection(d, part, beta_by_attr):
    # J_a(l) for every attribute a and multi-alternative nest l
    pairs_within = {l: [(j, k) for i1, j in enumerate(g) for k in g[i1 + 1:]]
                    for l, g in enumerate(part) if len(g) > 1}
    cross = [(j, k) for l1, g1 in enumerate(part) for g2 in part[l1 + 1:]
             for j in g1 for k in g2]

    def mean_cov(mat, pairs):
        if not pairs:
            return 0.0
        return float(np.mean([np.cov(mat[:, j], mat[:, k])[0, 1]
                              for j, k in pairs]))

    out = {}
    for a, mat in d['attrs'].items():
        b2 = beta_by_attr[a] ** 2
        cross_cov = mean_cov(mat, cross)
        out[a] = {l: b2 * (mean_cov(mat, pw) - cross_cov)
                  for l, pw in pairs_within.items()}
    return out


def attr_stats(d):
    attrs = list(d['attrs'].keys())
    X = build_X(d, attrs)
    ll_full, b = fit_mnl(X, d['chosen'])
    cov = np.linalg.inv(-num_hess(mnl_ll_fn(X, d['chosen']), b))
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    t = {a: (b[i] / se[i] if se[i] > 0 else np.nan) for i, a in enumerate(attrs)}
    ownLR = {}
    for i, a in enumerate(attrs):
        sub = [x for x in attrs if x != a]
        if not sub:
            ownLR[a] = np.nan
            continue
        ll_wo, _ = fit_mnl(build_X(d, sub), d['chosen'])
        ownLR[a] = 2 * (ll_full - ll_wo)
    beta_by_attr = {a: b[i] for i, a in enumerate(attrs)}
    return t, ownLR, beta_by_attr


ATTR_FIELDS = ["Dataset", "Winner_Nest", "Attribute", "Type", "t_stat",
               "Own_LR", "J_a", "Recommendation"]

FINAL_FIELDS = ["Dataset", "Nest", "LR", "p_LR", "Verdict",
                "Attributes_All", "Attributes_Kept", "Attributes_Dropped"]


def recommend(t):
    if t != t: 
        return "KEEP (t unavailable)"
    return "KEEP (significant)" if abs(t) >= 1.96 else "DROP (not significant)"


def select_attributes(d, part, label, writer=None, verbose=True):
    attrs = list(d['attrs'].keys())
    t, ownLR, beta_by_attr = attr_stats(d)
    Jmap = injection(d, part, beta_by_attr)
    Jsum = {a: float(sum(Jmap[a].values())) for a in attrs}

    if verbose:
        print(f"  nest {label}")

    dropped = []
    for a in attrs:
        rec = recommend(t[a])
        # never drop the last remaining attribute
        if rec.startswith("DROP") and len(attrs) - len(dropped) > 1:
            dropped.append(a)
        else:
            rec = rec if not rec.startswith("DROP") else "KEEP (last attribute)"
        typ = "indiv-specific?" if abs(Jsum[a]) < 1e-4 else "alt-specific"
        if writer is not None:
            writer.writerow({
                "Dataset": d['name'], "Winner_Nest": label, "Attribute": a,
                "Type": typ, "t_stat": f"{t[a]:.2f}",
                "Own_LR": f"{ownLR[a]:.2f}", "J_a": f"{Jsum[a]:+.4f}",
                "Recommendation": rec})
        if verbose:
            print(f"    {a:<6} t={t[a]:+6.2f} ownLR={ownLR[a]:8.1f} "
                  f"J={Jsum[a]:+.4f}  -> {rec}")

    kept = [a for a in attrs if a not in dropped]
    return kept, dropped


# ==========================================================================
#  Stage 3: generate the benchmark .dat instances from the selection
# ==========================================================================
DATA_DIR = os.path.join(HERE, "data_AAAI27")
RATIOS = (20, 50, 80)
INSTANCES = range(1, 11)


def _write_dat(path, A, chosen, part):
    n, J, K = A.shape
    with open(path, "w") as f:
        f.write(f"{n}\n{J}\n{K}\n{len(part)}\n")
        for i in range(n):
            for j in range(J):
                for s in range(K):
                    f.write(f"{A[i, j, s]} ")
                f.write("\n")
            f.write("\n")
        for i in range(n):
            for j in range(J):
                f.write(f"{j} ")
            f.write("\n")
            f.write(f"{int(chosen[i])}\n")
        f.write("\n")
        for nest in part:
            for a in nest:
                f.write(f"{a} ")
            f.write("\n")

def generate_dataset(d, part, kept, verbose=True):
    tag = f"{d['name']}"
    out_dir = os.path.join(DATA_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)

    A = np.stack([d['attrs'][a] for a in kept], axis=2)
    chosen = np.asarray(d['chosen'], int)
    N = A.shape[0]

    written = 0
    for ratio, inst in [(100, 1)] + [(r, i) for r in RATIOS for i in INSTANCES]:
        if ratio == 100:
            rows = np.arange(N)
        else:
            rng = np.random.default_rng(inst)
            rows = np.sort(rng.choice(N, size=int(round(N * ratio / 100.0)),
                                      replace=False))
        name = f"{tag}_{ratio}pct_{inst}"
        _write_dat(os.path.join(out_dir, f"{name}.dat"),
                   A[rows], chosen[rows], part)
        written += 1

    if verbose:
        print(f"  generated {written} instances -> data/{tag}/"
              + ("  (+ NQR reference solutions)" if False else ""))
    return written


# ==========================================================================
#  driver
# ==========================================================================
def main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Select nest structure then attributes, per dataset.")
    ap.add_argument("-d", nargs="+", default=None, help="datasets (default: all)")
    ap.add_argument("--generate", action="store_true", help="also write data/<ds>/*.dat for the selected specification (OVERWRITES existing instances)")
    args = ap.parse_args()

    loaders = LOADERS
    if args.d:
        want = {n.lower() for n in args.d}
        loaders = [f for f in LOADERS
                   if f.__name__[len('load_'):] in want]
        missing = want - {f.__name__[len('load_'):] for f in loaders}
        if missing:
            raise SystemExit(f"unknown dataset(s): {', '.join(sorted(missing))}")

    nest_f = open(NEST_CSV, "w", newline="")
    nest_w = csv.DictWriter(nest_f, fieldnames=NEST_FIELDS); nest_w.writeheader()
    attr_f = open(ATTR_CSV, "w", newline="")
    attr_w = csv.DictWriter(attr_f, fieldnames=ATTR_FIELDS); attr_w.writeheader()
    fin_f = open(FINAL_CSV, "w", newline="")
    fin_w = csv.DictWriter(fin_f, fieldnames=FINAL_FIELDS); fin_w.writeheader()

    final_rows = []
    for loader in loaders:
        d = loader()
        attrs = list(d['attrs'].keys())

        # ---- Stage 1: nest structure
        _, part, win_row = scan_nests(d, writer=nest_w)
        nest_f.flush()
        if part is None:
            print(f"  (no admissible nest structure -- {d['name']} skipped)")
            continue
        label = part_label(part, d['alts'])

        # ---- Stage 2: attributes under that nest
        kept, dropped = select_attributes(d, part, label, writer=attr_w)
        attr_f.flush()

        # ---- Stage 3: regenerate the benchmark instances (opt-in)
        if args.generate:
            generate_dataset(d, part, kept)

        row = {
            "Dataset": d['name'],
            "Nest": label,
            "LR": win_row["LR_Full"] if win_row else "",
            "p_LR": win_row["p_LR"] if win_row else "",
            "Verdict": win_row["Verdict"] if win_row else "override",
            "Attributes_All": "+".join(attrs),
            "Attributes_Kept": "+".join(kept),
            "Attributes_Dropped": "+".join(dropped) if dropped else "--",
        }
        fin_w.writerow(row); fin_f.flush()
        final_rows.append(row)

    nest_f.close(); attr_f.close(); fin_f.close()

    print(f"\n{'='*100}")
    print("FINAL SPECIFICATION PER DATASET (nest structure + attributes):")
    print(f"{'='*100}")
    print(f"{'Dataset':<12} | {'Nest':<44} | {'LR':>9} | "
          f"{'Attributes kept':<22} | Dropped")
    print("-" * 100)
    for r in final_rows:
        print(f"{r['Dataset']:<12} | {r['Nest']:<44} | {r['LR']:>9} | "
              f"{r['Attributes_Kept']:<22} | {r['Attributes_Dropped']}")
    print(f"\nWrote {NEST_CSV}\n      {ATTR_CSV}\n      {FINAL_CSV}")
    if not args.generate:
        print("Re-run with --generate to write data/<ds>/*.dat for these specifications.")


if __name__ == "__main__":
    main()
