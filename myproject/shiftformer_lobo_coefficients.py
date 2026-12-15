#!/usr/bin/env python
"""Leave-one-out coefficients for the ShiftFormer Pearson normalization rule.

Rule (log2(count+2) fixed):  log10 N = a + b * log10(median detected genes per cell),
snapped to the nearest of 1e3/1e4/1e5/1e6/no_norm (no_norm at log10(median library size)).

For each held-out group (default: a biosample = its RNA-input and ATAC-input samples together)
a, b are refitted on all OTHER samples and saved, so ShiftFormer can be run on the held-out
sample without using its own scores.

Fit (same as the original search, try_find_norm_equation/scripts/06 + 23):
  * score of a norm = x_mean of the Transformer_denoise Pearson summary (log2(count+2) rows)
  * acceptable      = score >= best of the 5 norms - tol * R, R = range of the 30 combo scores
  * objective       = acceptable + 0.01 * (score - best)
  * grid search on the standardized feature (intercept 1..8 by 0.02, slope -1.5..1.5 by 0.1)
    maximizing the mean training objective; tied optima -> the one closest to their center;
    converted back to the raw feature scale.

Outputs (out_dir):
  shiftformer_input_features.csv     median detected genes / library size per sample (cache)
  lobo_pearson_coefficients.csv      one row per held-out group: a, b and, for each held-out
                                     sample, predicted norm, best norm, acceptable or not
  lobo_pearson_summary.txt           acceptable counts (LOO, all-data fit, fixed 1e5)
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

OPTIONS = ["1000", "10000", "100000", "1000000", "no_norm"]
TRANS = "log2(count+2)"
INTERCEPT_GRID = np.arange(1.0, 8.0001, 0.02)
SLOPE_GRID = np.arange(-1.5, 1.5001, 0.1)
SUMMARY = ("{method}/given_*/Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm/"
           "plots_summary_pearson_col_gene_v1_recon_reverse_trans_norm.csv")


def norm_label(x):
    s = str(x).strip().strip('"')
    try:
        return str(int(float(s)))
    except ValueError:
        return s


def discover(root, datasets, method):
    rows = []
    for ds in datasets:
        for sdir in sorted(glob.glob(os.path.join(root, ds, "*_INPUT_*"))):
            m = re.match(r"(.+)_INPUT_(RNA|ATAC)$", os.path.basename(sdir))
            if not m or "peak_MSE" in sdir:
                continue
            sample, mod = m.groups()
            summ = glob.glob(os.path.join(sdir, SUMMARY.format(method=method)))
            mat = os.path.join(sdir, f"{sample}_{mod}", "Count_Matrix_norm_by_no_norm.feather")
            if summ and os.path.exists(mat):
                rows.append(dict(dataset=ds, sample=sample, modality=mod, summary=summ[0], matrix=mat))
    return pd.DataFrame(rows)


def input_features(path):
    """median detected genes (count > 0) and median library size over cells; same as shiftformer.rule"""
    df = pd.read_feather(path)
    if not pd.api.types.is_numeric_dtype(df.iloc[:, 0]) or df.columns[0] in ("pos", "index", ""):
        df = df.iloc[:, 1:]
    X = df.to_numpy(dtype=np.float64)
    return float(np.median((X > 0).sum(1))), float(np.median(X.sum(1)))


def scores(path):
    d = pd.read_csv(path)
    R = d.x_mean.max() - d.x_mean.min()                      # range over all 30 combos
    d = d[d.REP1_trans == TRANS].assign(norm=lambda x: x.REP1_norm.map(norm_label))
    s = d.set_index("norm").x_mean
    return s.loc[OPTIONS].to_numpy(float), R


def snap(pred, L):
    return np.argmin(np.abs(L - np.asarray(pred)[:, None]), axis=1)     # ties -> first option


def fit(x, O, L):
    """grid search on the standardized feature; returns raw-scale (a, b)"""
    mu, sd = x.mean(), x.std() + 1e-12
    z = (x - mu) / sd
    rows = np.arange(len(z))
    best, params = -np.inf, []
    for b in SLOPE_GRID:
        pred = INTERCEPT_GRID[:, None] + b * z[None, :]
        idx = np.argmin(np.abs(L[None] - pred[:, :, None]), axis=2)
        val = O[rows[None], idx].mean(1)
        mx = val.max()
        sel = [(a, b) for a in INTERCEPT_GRID[np.isclose(val, mx, atol=1e-12)]]
        if mx > best + 1e-12:
            best, params = mx, sel
        elif np.isclose(mx, best, atol=1e-12):
            params += sel
    P = np.array(params)
    sc = P.std(0) + 1e-9
    a, b = P[np.argmin((((P - P.mean(0)) / sc) ** 2).sum(1))]
    return a - b / sd * mu, b / sd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/dcs11/hongkai/data/yhu1/One_Shifting_Results")
    ap.add_argument("--datasets", default="HCA,ENCODE,10x", help="training pool folders, comma separated")
    ap.add_argument("--method", default="Transformer_denoise")
    ap.add_argument("--tol", type=float, default=0.02, help="acceptable if within tol * R of the best norm")
    ap.add_argument("--holdout", choices=["biosample", "sample"], default="biosample",
                    help="biosample: leave out RNA + ATAC of a biosample together; sample: one matrix")
    ap.add_argument("--exclude", default="", help="sample names never used for training, comma separated")
    ap.add_argument("--out_dir", default="/dcs11/hongkai/data/yhu1/One_Shifting_Results/ShiftFormer")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    U = discover(a.root, a.datasets.split(","), a.method)
    excl = set(filter(None, a.exclude.split(",")))
    U = U[~U["sample"].isin(excl)].reset_index(drop=True)
    print(f"{len(U)} samples ({U['sample'].nunique()} biosamples) from {a.datasets}")

    cache = os.path.join(a.out_dir, "shiftformer_input_features.csv")
    F = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=["matrix"])
    new = U[~U.matrix.isin(F.matrix)]
    if len(new):
        feats = []
        for _, u in new.iterrows():
            det, lib = input_features(u.matrix)
            feats.append(dict(matrix=u.matrix, median_detected_genes=det, median_library_size=lib))
            print(f"  features {u['sample']} {u.modality}: detected {det:g}, library {lib:g}")
        F = pd.concat([F, pd.DataFrame(feats)], ignore_index=True)
        F.to_csv(cache, index=False)
    U = U.merge(F, on="matrix", how="left")

    SR = [scores(p) for p in U.summary]
    S = np.array([s for s, _ in SR])
    R = np.array([r for _, r in SR])
    A = S >= S.max(1, keepdims=True) - a.tol * R[:, None] - 1e-12
    O = A + 0.01 * (S - S.max(1, keepdims=True))
    x = np.log10(U.median_detected_genes.clip(lower=1).to_numpy())
    L = np.column_stack([np.tile([3., 4., 5., 6.], (len(U), 1)),
                         np.log10(U.median_library_size.clip(lower=1).to_numpy())])

    key = U["sample"] if a.holdout == "biosample" else U["sample"] + "|" + U.modality
    out, ok = [], np.zeros(len(U), bool)
    for g in key.unique():
        te, tr = np.where(key == g)[0], np.where(key != g)[0]
        ca, cb = fit(x[tr], O[tr], L[tr])
        ch = snap(ca + cb * x[te], L[te])
        ok[te] = A[te, ch]
        for i, j in zip(te, ch):
            out.append(dict(holdout=g, dataset=U.dataset[i], sample=U["sample"][i], modality=U.modality[i],
                            n_train=len(tr), a=round(ca, 6), b=round(cb, 6),
                            median_detected_genes=U.median_detected_genes[i],
                            median_library_size=U.median_library_size[i],
                            predicted_log10N=round(ca + cb * x[i], 4), predicted_norm=OPTIONS[j],
                            best_norm=OPTIONS[int(S[i].argmax())],
                            acceptable_norms=";".join(o for o, f in zip(OPTIONS, A[i]) if f),
                            acceptable=bool(A[i, j])))
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(a.out_dir, "lobo_pearson_coefficients.csv"), index=False)

    ca, cb = fit(x, O, L)
    ins = A[np.arange(len(U)), snap(ca + cb * x, L)]
    fx = A[:, OPTIONS.index("100000")]
    mod = U.modality.to_numpy()
    f = lambda v: (f"{v.sum()}/{len(v)} (RNA {v[mod == 'RNA'].sum()}/{(mod == 'RNA').sum()}, "
                   f"ATAC {v[mod == 'ATAC'].sum()}/{(mod == 'ATAC').sum()})")
    lines = [f"training pool: {a.datasets}  method: {a.method}  tol: {a.tol}  holdout: {a.holdout}",
             f"leave-one-{a.holdout}-out acceptable: {f(ok)}",
             f"all-data fit a={ca:.3f} b={cb:.3f}  in-sample acceptable: {f(ins)}",
             f"fixed 1e5 acceptable: {f(fx)}",
             f"coefficients across folds: a {res.a.min():.3f}..{res.a.max():.3f}, "
             f"b {res.b.min():.3f}..{res.b.max():.3f}"]
    open(os.path.join(a.out_dir, "lobo_pearson_summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
