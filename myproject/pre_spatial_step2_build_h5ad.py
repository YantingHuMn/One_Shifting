"""
pre_spatial_step2_build_h5ad.py

Spatial preprocessing, step 2 of 2 (step 1: pre_spatial_step1_atac_matrix.R)

Purpose: combine RNA counts (copied raw files) with the ATAC matrices from step 1
into one multiome h5ad per sample. The layout matches the HCA / ENCODE h5ad
in One_Shifting_data, as written by
    /dcs07/hongkai/data/mjiang/scMultiomics/script/combine_rna_atac.py
  X   : cells x [RNA genes | ATAC peaks], float32 CSR, raw counts
  var : feature_types ("Gene Expression" / "Chromatin Accessibility"), genome,
        interval, mod ("rna" / "atac"), gene_name
  obs : database, dataset, batch, tissue, libsize_rna, libsize_atac
Additions (not in the HCA files; the loader ignores them):
  obsm["spatial"] : spot / cell coordinates
  var["gene_name_raw"] : gene name as given in the raw file

Output:
  <out_root>/HumanBrain_50um/multi_HumanBrain_50um_DHS_blacklist_rm_noY.h5ad
  <out_root>/HumanMelanoma_SlideTags/multi_HumanMelanoma_SlideTags_peaks_blacklist_rm_noY.h5ad
    ("peaks", not "DHS": this sample has no fragment file, so ATAC uses the
     cellranger-arc peaks instead of the DHS regions; see step 1)

Usage: python pre_spatial_step2_build_h5ad.py <raw_dir> <inter_dir> <out_root>
"""
import os
import sys
import tarfile

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
from scipy.sparse import csr_matrix

raw_dir, inter_dir, out_root = sys.argv[1], sys.argv[2], sys.argv[3]
print("raw_dir  :", raw_dir)
print("inter_dir:", inter_dir)
print("out_root :", out_root)
print("anndata version:", ad.__version__)

DATABASE = "spatial"
GENOME = "GRCh38"


def read_atac(sample):
    """ATAC peak x cell matrix written by step 1 -> AnnData (cells x peaks)."""
    d = os.path.join(inter_dir, sample)
    m = scipy.io.mmread(os.path.join(d, "atac_counts.mtx")).T.tocsr()
    peaks = pd.read_csv(os.path.join(d, "atac_peaks.txt"), header=None)[0].astype(str).values
    cells = pd.read_csv(os.path.join(d, "atac_barcodes.txt"), header=None)[0].astype(str).values
    atac = ad.AnnData(X=m, obs=pd.DataFrame(index=cells), var=pd.DataFrame(index=peaks))
    # Same var columns as combine_rna_atac.py
    atac.var["mod"] = "atac"
    atac.var["interval"] = atac.var_names.str.replace(r"^(chr[^-]+)-", r"\1:", regex=True)
    atac.var["feature_types"] = "Chromatin Accessibility"
    atac.var["genome"] = GENOME
    atac.var["gene_name"] = atac.var_names
    atac.var["gene_name_raw"] = atac.var_names
    print(f"  ATAC: {atac.n_obs} cells x {atac.n_vars} peaks")
    return atac


def combine_and_write(rna, atac, sample, tissue, coords, out_name, extra_obs=None):
    """Align cells, concatenate RNA | ATAC as combine_rna_atac.py does, write h5ad."""
    shared = [c for c in rna.obs_names if c in set(atac.obs_names)]
    print(f"  cells: RNA {rna.n_obs}, ATAC {atac.n_obs}, shared {len(shared)}")
    assert len(shared) == rna.n_obs == atac.n_obs, "RNA and ATAC cell sets differ"
    rna, atac = rna[shared].copy(), atac[shared].copy()

    adata = ad.concat([rna, atac], merge="same", axis=1)
    adata.obs["database"] = DATABASE
    adata.obs["dataset"] = sample
    adata.obs["batch"] = f"{DATABASE}-{sample}"
    adata.obs["tissue"] = tissue
    adata.obs["libsize_rna"] = np.asarray(rna.X.sum(axis=1)).ravel()
    adata.obs["libsize_atac"] = np.asarray(atac.X.sum(axis=1)).ravel()
    if extra_obs is not None:
        for col in extra_obs.columns:
            adata.obs[col] = extra_obs.loc[adata.obs_names, col].values
    adata.obsm["spatial"] = coords.loc[adata.obs_names].values.astype(np.float64)
    adata.X = csr_matrix(adata.X).astype(np.float32)

    # Sanity checks
    ft = adata.var["feature_types"].value_counts()
    print("  feature_types:", ft.to_dict())
    assert adata.var_names.is_unique, "duplicated feature names"
    assert np.all(adata.X.data == np.round(adata.X.data)), "non-integer counts"

    out_dir = os.path.join(out_root, sample)
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, out_name)
    adata.write_h5ad(out_file)
    print(f"  wrote {out_file}")
    print(f"  {sample}: Number of cells: {adata.n_obs}, Number of features: {adata.n_vars}")
    print(f"  median libsize RNA {np.median(adata.obs.libsize_rna):.0f}, "
          f"ATAC {np.median(adata.obs.libsize_atac):.0f}\n")


# =============================================================================
# Sample 1: HumanBrain_50um
# =============================================================================
sample = "HumanBrain_50um"
print(f"\n==================== {sample} ====================")
s_raw = os.path.join(raw_dir, sample)

# RNA: GEO gene x spot table (header line has no gene column name)
rna_df = pd.read_csv(os.path.join(s_raw, "GSM6206885_HumanBrain_50um_matrix.tsv.gz"),
                     sep="\t", index_col=0)
print(f"  RNA raw table: {rna_df.shape[0]} genes x {rna_df.shape[1]} spots")

# Gene name repair from step 1 (GEO '-' -> '.' artefact), row by row in file order
name_map = pd.read_csv(os.path.join(inter_dir, sample, "rna_gene_name_map.csv"))
assert (name_map["geo_name"].values == rna_df.index.values).all(), "gene map order mismatch"
print("  gene name repair:", name_map["rule"].value_counts().to_dict())

rna = ad.AnnData(X=csr_matrix(rna_df.values.T.astype(np.float32)),
                 obs=pd.DataFrame(index=rna_df.columns.astype(str)),
                 var=pd.DataFrame(index=name_map["gene_name"].values))
rna.var["mod"] = "rna"
rna.var["interval"] = np.nan          # GEO table has no coordinates
rna.var["feature_types"] = "Gene Expression"
rna.var["genome"] = GENOME
rna.var["gene_name"] = rna.var_names  # symbols only; no Ensembl IDs in the GEO table
rna.var["gene_name_raw"] = name_map["geo_name"].values
del rna_df

atac = read_atac(sample)

# Spot coordinates from the GEO spatial tarball (Visium-style tissue_positions_list.csv)
with tarfile.open(os.path.join(s_raw, "GSM6206884_HumanBrain_50um_spatial.tar.gz")) as tf:
    f = tf.extractfile("HumanBrain_50um_spatial/tissue_positions_list.csv")
    pos = pd.read_csv(f, header=None,
                      names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"])
pos["barcode"] = pos["barcode"].str.strip()
pos = pos.set_index("barcode")
print(f"  spatial positions: {len(pos)}, in_tissue: {int(pos.in_tissue.sum())}")
assert set(rna.obs_names) <= set(pos.index)

combine_and_write(
    rna, atac, sample, tissue="brain",
    coords=pos[["array_row", "array_col"]],
    out_name=f"multi_{sample}_DHS_blacklist_rm_noY.h5ad",
)

# =============================================================================
# Sample 2: HumanMelanoma_SlideTags
# =============================================================================
sample = "HumanMelanoma_SlideTags"
print(f"\n==================== {sample} ====================")
s_raw = os.path.join(raw_dir, sample)
mtx_dir = os.path.join(s_raw, "HumanMelanomaMultiome_rna")

feat = pd.read_csv(os.path.join(mtx_dir, "features.tsv.gz"), sep="\t", header=None,
                   names=["gene_ids", "gene_name", "feature_types", "chr", "start", "end"])
bcs = pd.read_csv(os.path.join(mtx_dir, "barcodes.tsv.gz"), header=None)[0].values
m = scipy.io.mmread(os.path.join(mtx_dir, "matrix.mtx.gz")).T.tocsr()   # barcodes x features
print(f"  10x matrix: {m.shape[0]} barcodes x {m.shape[1]} features")

sp = pd.read_csv(os.path.join(s_raw, "HumanMelanomaMultiome_spatial.csv"), skiprows=[1])  # row 2 = TYPE
sp = sp.set_index("NAME")
cell_idx = pd.Index(bcs).get_indexer(sp.index)
assert (cell_idx >= 0).all()
print(f"  spatial cells: {len(sp)} of {len(bcs)} barcodes")

# RNA: Gene Expression rows; var_names = Ensembl IDs, as in the HCA h5ad
ge = (feat["feature_types"] == "Gene Expression").values
rna = ad.AnnData(X=m[cell_idx][:, ge].astype(np.float32),
                 obs=pd.DataFrame(index=sp.index.astype(str)),
                 var=pd.DataFrame(index=feat.loc[ge, "gene_ids"].values))
rna.var["mod"] = "rna"
rna.var["interval"] = (feat.loc[ge, "chr"] + ":" + feat.loc[ge, "start"].astype(str)
                       + "-" + feat.loc[ge, "end"].astype(str)).values
rna.var["feature_types"] = "Gene Expression"
rna.var["genome"] = GENOME
rna.var["gene_name"] = feat.loc[ge, "gene_name"].values
rna.var["gene_name_raw"] = feat.loc[ge, "gene_name"].values
print(f"  RNA: {rna.n_obs} cells x {rna.n_vars} genes")

atac = read_atac(sample)

combine_and_write(
    rna, atac, sample, tissue="melanoma",
    coords=sp[["X", "Y"]],
    out_name=f"multi_{sample}_peaks_blacklist_rm_noY.h5ad",
    extra_obs=sp[["cell_type"]],
)

print("Step 2 finished.")
