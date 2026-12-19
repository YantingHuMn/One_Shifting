"""Run ShiftFormer (transformation default log2(count+2), rule-chosen norm) on one input matrix.
Usage: python run_shiftformer.py <input Count_Matrix_norm_by_no_norm.feather> <out_dir>
                                 [--pearson_intercept A --pearson_slope B]
                                 [--transformation {log2(count+2),sqrt+1,count+1}]
Writes pearson_/spearman_reconstruct_trans_by_<trans>_norm_by_<N>.feather, config.json, report.txt
Without --pearson_intercept/--pearson_slope the package default rule (2.048, 0.781) is used.
With them: log10 N = A + B * log10(median detected genes), snapped as in the package
(e.g. leave-one-out coefficients from shiftformer_lobo_coefficients.py).
With --transformation other than log2(count+2) the results go into the same out_dir without
removing anything there: the feathers already carry <trans> in their names, and config.json /
report.txt are written as config_trans_by_<trans>.json / report_trans_by_<trans>.txt so the
log2(count+2) ones are kept. Note: the norm rule was fitted for log2(count+2) only.
"""
import argparse
import os
import shutil
import tempfile

import numpy as np

import shiftformer
from shiftformer import rule
from shiftformer.workflow import safe_filename_part

DEFAULT_TRANS = "log2(count+2)"

ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("out_dir")
ap.add_argument("--pearson_intercept", type=float)
ap.add_argument("--pearson_slope", type=float)
ap.add_argument("--transformation", default=DEFAULT_TRANS, choices=[DEFAULT_TRANS, "sqrt+1", "count+1"],
                help="transformation (default log2(count+2))")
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
print(f"[run_shiftformer] transformation: {a.transformation}")

if a.transformation == DEFAULT_TRANS:
    shiftformer.run(a.input, out_dir=a.out_dir, device="cpu", threads=1, **kw)
else:
    res = shiftformer.run(a.input, out_dir=None, device="cpu", threads=1,
                          transformation=a.transformation, **kw)
    # save into a private temp dir first (tasks for other transformations may share out_dir),
    # then move the files into out_dir, renaming config.json / report.txt
    os.makedirs(a.out_dir, exist_ok=True)
    tag = safe_filename_part(a.transformation)
    tmp = tempfile.mkdtemp(prefix=f".tmp_trans_by_{tag}_", dir=a.out_dir)
    try:
        res.save(tmp)
        rename = {"config.json": f"config_trans_by_{tag}.json", "report.txt": f"report_trans_by_{tag}.txt"}
        for f in os.listdir(tmp):
            os.replace(os.path.join(tmp, f), os.path.join(a.out_dir, rename.get(f, f)))
            print(f"[run_shiftformer] saved {os.path.join(a.out_dir, rename.get(f, f))}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
