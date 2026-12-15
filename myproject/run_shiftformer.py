"""Run ShiftFormer (fixed log2(count+2), rule-chosen norm) on one input matrix.
Usage: python run_shiftformer.py <input Count_Matrix_norm_by_no_norm.feather> <out_dir>
                                 [--pearson_intercept A --pearson_slope B]
Writes pearson_/spearman_reconstruct_trans_by_<trans>_norm_by_<N>.feather, config.json, report.txt
Without --pearson_intercept/--pearson_slope the package default rule (2.048, 0.781) is used.
With them: log10 N = A + B * log10(median detected genes), snapped as in the package
(e.g. leave-one-out coefficients from shiftformer_lobo_coefficients.py).
"""
import argparse

import numpy as np

import shiftformer
from shiftformer import rule

ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("out_dir")
ap.add_argument("--pearson_intercept", type=float)
ap.add_argument("--pearson_slope", type=float)
a = ap.parse_args()

kw = {}
if (a.pearson_intercept is None) != (a.pearson_slope is None):
    ap.error("give both --pearson_intercept and --pearson_slope, or neither")
if a.pearson_intercept is not None:
    def lobo_pearson_formula(counts):
        f = rule.input_features(counts)
        return rule.snap_log10N(a.pearson_intercept + a.pearson_slope * np.log10(f["median_detected_genes"]),
                                f["median_library_size"])
    lobo_pearson_formula.__name__ = f"lobo_pearson_formula(a={a.pearson_intercept}, b={a.pearson_slope})"
    kw["pearson_formula"] = lobo_pearson_formula
    print(f"[run_shiftformer] pearson rule: log10 N = {a.pearson_intercept} + {a.pearson_slope} * "
          f"log10(median detected genes)")

shiftformer.run(a.input, out_dir=a.out_dir, device="cpu", threads=1, **kw)
