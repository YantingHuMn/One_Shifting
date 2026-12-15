# =============================================================================
# pre_spatial_step1_atac_matrix.R
#
# Spatial preprocessing, step 1 of 2 (step 2: pre_spatial_step2_build_h5ad.py)
#
# Purpose: build the ATAC feature x cell count matrices for the two human
# spatial RNA+ATAC datasets, following the same rules used for the HCA / ENCODE /
# 10x h5ad files in One_Shifting_data. The reference script is:
#   /dcs07/hongkai/data/mjiang/scMultiomics/script/atac_mapping_rds.R
#     - DHS list : ENCODE_human_mouse_DHS_noY.rda  -> human_regions (no chrY)
#     - counting : Signac::FeatureMatrix(fragments, features = human_regions)
#     - filter   : drop DHS overlapping blacklist_hg38_unified
#
# Input  (read only, copied from /dcs05/hongkai/data/kle31/SpatialPred/data,
#         see <raw_dir>/COPY_MANIFEST.txt):
#   <raw_dir>/HumanBrain_50um/GSM6206884_HumanBrain_50um_fragments.tsv.gz
#   <raw_dir>/HumanBrain_50um/GSM6206885_HumanBrain_50um_matrix.tsv.gz
#   <raw_dir>/HumanMelanoma_SlideTags/HumanMelanomaMultiome_rna/{matrix.mtx.gz,features.tsv.gz,barcodes.tsv.gz}
#   <raw_dir>/HumanMelanoma_SlideTags/HumanMelanomaMultiome_spatial.csv
#
# Output (<inter_dir>/<sample>/):
#   atac_counts.mtx, atac_peaks.txt, atac_barcodes.txt   ATAC peak x cell counts
#   HumanBrain_50um only: rna_gene_name_map.csv           GEO gene name repair
#
# Usage: Rscript pre_spatial_step1_atac_matrix.R <raw_dir> <inter_dir> <dhs_rda>
# =============================================================================

suppressPackageStartupMessages({
    library(Signac)
    library(GenomicRanges)
    library(Matrix)
    library(Rsamtools)
    library(data.table)
    library(EnsDb.Hsapiens.v86)
})

args <- commandArgs(trailingOnly = TRUE)
raw_dir   <- args[1]
inter_dir <- args[2]
dhs_rda   <- args[3]

cat("raw_dir  :", raw_dir, "\n")
cat("inter_dir:", inter_dir, "\n")
cat("dhs_rda  :", dhs_rda, "\n")
cat("Signac version:", as.character(packageVersion("Signac")), "\n\n")

# Loads human_regions (DHS index, chrY already removed) and blacklist_hg38_unified
load(dhs_rda)
stopifnot(!("chrY" %in% as.character(seqnames(human_regions))))
cat("DHS regions (human, noY):", length(human_regions), "\n")
cat("Blacklist regions:", length(blacklist_hg38_unified), "\n\n")

write_counts <- function(mat, out_dir) {
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
    writeMM(mat, file.path(out_dir, "atac_counts.mtx"))
    writeLines(rownames(mat), file.path(out_dir, "atac_peaks.txt"))
    writeLines(colnames(mat), file.path(out_dir, "atac_barcodes.txt"))
    cat("Saved", nrow(mat), "peaks x", ncol(mat), "cells to", out_dir, "\n")
    cat("Total ATAC counts:", sum(mat), "\n\n")
}

# =============================================================================
# Sample 1: HumanBrain_50um (DBiT, Zhang et al. 2023, GSM6206884 / GSM6206885)
#   ATAC from fragments -> counted on DHS (same as HCA)
# =============================================================================
sample <- "HumanBrain_50um"
cat("==================== ", sample, " ====================\n")
s_raw   <- file.path(raw_dir, sample)
s_inter <- file.path(inter_dir, sample)
dir.create(s_inter, recursive = TRUE, showWarnings = FALSE)

# ---- Cells: all spots in the GEO RNA matrix (every spot is in tissue) ----
rna_file <- file.path(s_raw, "GSM6206885_HumanBrain_50um_matrix.tsv.gz")
# The header line has one fewer field than data rows (no gene column name),
# so read it directly: it is exactly the spot barcodes
con <- gzfile(rna_file); rna_header <- strsplit(readLines(con, n = 1), "\t")[[1]]; close(con)
rna_cells <- rna_header[grepl("^[ACGT]{16}$", rna_header)]
stopifnot(length(rna_cells) == length(rna_header))
cat("RNA spots:", length(rna_cells), "\n")

# Fragment barcodes carry a "-1" suffix that the RNA barcodes do not
frag_cells <- paste0(rna_cells, "-1")

# ---- Tabix index: Signac needs <fragments>.tbi next to the fragment file.
#      To keep raw/ untouched we copy the fragment file into the intermediate
#      folder and index the copy. (A symlink does not work: Signac resolves it
#      to the raw path and looks for the .tbi there.) ----
frag_raw  <- file.path(s_raw, "GSM6206884_HumanBrain_50um_fragments.tsv.gz")
frag_link <- file.path(s_inter, basename(frag_raw))
if (!file.exists(frag_link)) {
    stopifnot(file.copy(frag_raw, frag_link, copy.date = TRUE))
    stopifnot(unname(tools::md5sum(frag_raw)) == unname(tools::md5sum(frag_link)))
}
if (!file.exists(paste0(frag_link, ".tbi"))) {
    cat("Building tabix index ...\n")
    indexTabix(frag_link, format = "bed")
}

# FeatureMatrix takes ~1 h. If a previous run already wrote all three outputs
# (atac_barcodes.txt is written last), reuse them. Delete the files to recount.
if (file.exists(file.path(s_inter, "atac_barcodes.txt"))) {
    cat("ATAC outputs already exist in", s_inter, "-> SKIP FeatureMatrix (delete them to recount)\n\n")
} else {
    frag <- CreateFragmentObject(path = frag_link, cells = frag_cells, validate.fragments = TRUE)
    cat("Counting fragments on DHS regions (Signac::FeatureMatrix) ...\n")
    t0 <- Sys.time()
    featmat <- FeatureMatrix(fragments = frag, features = human_regions, cells = frag_cells, verbose = TRUE)
    cat("FeatureMatrix done in", format(Sys.time() - t0), "\n")
    cat("FeatureMatrix dim:", dim(featmat), "\n")

    # ---- Remove DHS overlapping the blacklist (same rule as atac_mapping_rds.R).
    #      Done by region name, so it does not depend on FeatureMatrix row order ----
    dhs_over <- unique(queryHits(findOverlaps(human_regions, blacklist_hg38_unified)))
    black_names <- unique(GRangesToString(human_regions[dhs_over]))
    featmat <- featmat[!(rownames(featmat) %in% black_names), ]
    cat("After blacklist removal:", dim(featmat), "\n")

    # Strip the "-1" so ATAC barcodes match the RNA barcodes
    colnames(featmat) <- sub("-1$", "", colnames(featmat))
    write_counts(featmat, s_inter)
    rm(featmat); invisible(gc())
}

# ---- RNA gene-name repair ----
# Every '-' in the GEO gene names was turned into '.' (R make.names), e.g.
# MRPL20-AS1 -> MRPL20.AS1, so these genes would not match EnsDb gene names in
# load_rna_atac_from_h5ad.R. Restore a name only if make.names() of exactly one
# EnsDb.Hsapiens.v86 symbol (the annotation used by the loader) gives it, and
# the restored name does not clash with another gene in the matrix.
geo_genes <- fread(rna_file, select = 1, header = FALSE, skip = 1)[[1]]
ens_sym <- unique(genes(EnsDb.Hsapiens.v86)$gene_name)
ens_sym <- ens_sym[!is.na(ens_sym) & ens_sym != ""]
# (column is called "mk", not "key": key= is a reserved argument of data.table())
key_tab <- data.table(symbol = ens_sym, mk = make.names(ens_sym))
key_tab <- key_tab[, .(symbol = symbol[1], n = .N), by = mk]

map <- data.table(geo_name = geo_genes, gene_name = geo_genes, rule = "unchanged")
cand <- map$geo_name %in% key_tab$mk & !(map$geo_name %in% ens_sym)
hit  <- key_tab[match(map$geo_name[cand], key_tab$mk)]
idx  <- which(cand)
ok   <- hit$n == 1 & !(hit$symbol %in% geo_genes)
map$gene_name[idx[ok]]  <- hit$symbol[ok]
map$rule[idx[ok]]       <- "restored_from_make.names"
map$rule[idx[!ok]]      <- "ambiguous_kept_geo_name"
stopifnot(!anyDuplicated(map$gene_name))
fwrite(map, file.path(s_inter, "rna_gene_name_map.csv"))
cat("RNA gene name map:\n"); print(table(map$rule))
cat("\n")

# =============================================================================
# Sample 2: HumanMelanoma_SlideTags (Slide-tags multiome, cellranger-arc 2.0.2)
#   No fragment file is available, so the DHS counting above is impossible.
#   We use the cellranger-arc peaks, with the same filters: standard chromosomes,
#   no chrY, no blacklist overlap.
# =============================================================================
sample <- "HumanMelanoma_SlideTags"
cat("==================== ", sample, " ====================\n")
s_raw   <- file.path(raw_dir, sample)
s_inter <- file.path(inter_dir, sample)

mtx_dir  <- file.path(s_raw, "HumanMelanomaMultiome_rna")
features <- fread(file.path(mtx_dir, "features.tsv.gz"), header = FALSE,
                  col.names = c("id", "name", "type", "chr", "start", "end"))
barcodes <- fread(file.path(mtx_dir, "barcodes.tsv.gz"), header = FALSE)[[1]]
mat <- readMM(gzfile(file.path(mtx_dir, "matrix.mtx.gz")))
mat <- as(mat, "CsparseMatrix")
cat("10x matrix:", dim(mat), " (features x barcodes)\n")

# Cells = cells with spatial coordinates (the published cell set)
sp <- fread(file.path(s_raw, "HumanMelanomaMultiome_spatial.csv"))[-1]   # row 2 is a TYPE row
cells <- sp$NAME
stopifnot(all(cells %in% barcodes))
cat("Spatial cells:", length(cells), "of", length(barcodes), "barcodes\n")

pk <- which(features$type == "Peaks")
atac <- mat[pk, match(cells, barcodes)]
peak_gr <- GRanges(features$chr[pk], IRanges(features$start[pk], features$end[pk]))
rownames(atac) <- GRangesToString(peak_gr)        # chr-start-end, as in the HCA h5ad
colnames(atac) <- cells
cat("Peaks:", nrow(atac), "\n")

keep_chr   <- as.character(seqnames(peak_gr)) %in% paste0("chr", c(1:22, "X"))
in_black   <- overlapsAny(peak_gr, blacklist_hg38_unified)
cat("Drop non-standard contigs + chrY:", sum(!keep_chr), "\n")
cat("Drop blacklist overlap (standard chr):", sum(keep_chr & in_black), "\n")
atac <- atac[keep_chr & !in_black, ]
write_counts(atac, s_inter)

cat("Step 1 finished.\n")
sessionInfo()
