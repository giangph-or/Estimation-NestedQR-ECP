"""
Shared I/O for the LARGE-SCALE LogitQR benchmarks (Expedia, LPMC, NHTS).

These three datasets differ from the eight NQR benchmarks in ways that matter for the pipeline, so they share this helper instead of the per-dataset Transform_*.py template:

  * They are LogitQR problems (flat choice among a menu; no nest), so the .dat is written with a single trivial grand-nest -- ExpConeSolver in ECP_LogitQR.py reads nAlternatives/attributes/choice-sets and ignores the nest section entirely.
  * Choice sets are RAGGED (Expedia: 5-38 hotels per search). The .dat handles this exactly the way ECP_LogitQR.py consumes it:
      - nAlternatives is the max menu size.
      - Every individual's attribute block is written for all slots (unavailable slots zero-padded).
      - choice_sets[i] lists only the available slot ids.
  * They are large, so the writer streams per individual (no giant string).

`write_dat` produces a file byte-compatible with ECP_LogitQR.Data.read_data.

emit(): the standard {20,50,80}%x10 + 100% pool loop, sampling individuals (searches / trips) from the capped pool.
"""

import os

NEG = -1.0e30


def write_dat(path, X, avail, chosen, fmt="{:g}"):
    N, J, K = X.shape
    with open(path, "w") as f:
        f.write(f"{N}\n{J}\n{K}\n1\n")
        for i in range(N):
            rows = "\n".join(" ".join(fmt.format(v) for v in X[i, j])
                             for j in range(J))
            f.write(rows + "\n\n")
        for i in range(N):
            cs = " ".join(str(j) for j in range(J) if avail[i, j])
            f.write(cs + "\n" + str(int(chosen[i])) + "\n")
        f.write("\n" + " ".join(str(j) for j in range(J)) + "\n")


def emit(name, X, avail, chosen, out_root, ratios=(20, 50, 80), n_inst=10, sol_root=None):
    P = len(chosen)
    data_dir = os.path.join(out_root, "data", name)
    os.makedirs(data_dir, exist_ok=True)

    jobs = [(100, 1)] + [(r, i) for r in ratios for i in range(1, n_inst + 1)]
    for ratio, inst in jobs:
        if ratio == 100:
            idx = np.arange(P)
        else:
            rng = np.random.default_rng(inst)
            k = int(round(0.01 * ratio * P))
            idx = np.sort(rng.choice(P, size=k, replace=False))
        Xi, Ai, Ci = X[idx], avail[idx], chosen[idx]
        stem = f"{name}_{ratio}pct_{inst}"
        dat = os.path.join(data_dir, stem + ".dat")
        write_dat(dat, Xi, Ai, Ci)
        msg = f"[{stem}] N={len(idx)} J={X.shape[1]} K={X.shape[2]}"

        print(msg)
