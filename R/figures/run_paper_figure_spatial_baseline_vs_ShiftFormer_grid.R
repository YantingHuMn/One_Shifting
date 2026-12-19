# Spatial grid figure: ShiftFormer vs published baselines, both modalities in one figure
#
# One figure per input modality. Rows are samples; the columns are Pearson (scVI / DCA /
# SAVER) followed by Spearman (scVI / DCA / SAVER), so each sample x correlation block is
# that sample's ShiftFormer reconstruction against the three baselines.
# Every panel is the same per-gene hexbin scatter as run_paper_figure_baseline_vs_ShiftFormer.R
# (x = baseline, y = ShiftFormer, correlation with the other modality as ground truth),
# annotated with the share of genes above y = x; the subtitle gives ShiftFormer's transformation
# and rule-chosen normalization.
#
# ShiftFormer's reconstruction is the one named by outputs.<corr>.file in
# <sample>_INPUT_<modality>/<method>/config.json (log2(count+2) unless renamed). Its per-gene
# correlation is read from the cache written by run_paper_figure_baseline_vs_ShiftFormer.R,
#   <method>/Figures_col/<d_pearson_|g_spearman_>col_scatter_v1_trans_<T>_norm_<N>_v2_trans_no_trans_norm_no_norm.csv
# and computed the same way (col_cor_generic, no gene filter, NA -> 0) when that cache is
# missing or older than the reconstruction.
#
# Usage: Rscript run_paper_figure_spatial_baseline_vs_ShiftFormer_grid.R <base_dir> <folder_name>
#            <method> <out_dir> [corr_methods] [tsv_path] [panel_in]
# Output: <out_dir>/<folder>_<method>_<modality>_baseline_vs_<method>_grid.png and .csv

suppressPackageStartupMessages({
    library(dplyr)
    library(ggplot2)
    library(arrow)
    library(jsonlite)
})

# col_cor_generic.R sits in R/, one level above this script
script_dir <- local({
    f <- sub("^--file=", "", grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE))
    if (length(f) == 1) dirname(normalizePath(f)) else "."
})
source(file.path(script_dir, "..", "col_cor_generic.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
    stop("Usage: Rscript run_paper_figure_spatial_baseline_vs_ShiftFormer_grid.R <base_dir> <folder_name> ",
         "<method> <out_dir> [corr_methods] [tsv_path] [panel_in]")
}
base_dir     <- args[1]
folder_name  <- args[2]
method       <- args[3]
out_dir      <- args[4]
corr_methods <- if (length(args) >= 5 && nzchar(args[5])) strsplit(args[5], ",")[[1]] else c("pearson", "spearman")
tsv_path     <- if (length(args) >= 6 && nzchar(args[6])) args[6] else
                file.path(base_dir, paste0(folder_name, "_input_sample_pairs.tsv"))
panel_in     <- if (length(args) >= 7 && nzchar(args[7])) as.numeric(args[7]) else 0.9

BASELINES  <- c("scVI", "DCA", "SAVER")
MODALITIES <- c("RNA", "ATAC")
V2_TRANS <- "no_trans"
V2_NORM  <- "no_norm"
AXIS_MIN <- -0.2

prefix_for <- function(corr_method) {
    switch(corr_method, pearson = "d_pearson_", spearman = "g_spearman_",
           stop("corr_method must be pearson or spearman, got: ", corr_method))
}
corr_display <- function(corr_method) {
    switch(corr_method, pearson = "Pearson Correlation", spearman = "Spearman Correlation", corr_method)
}
method_display <- if (method == "ShiftFormer") "ShiftFormer" else method
# gradient colours from sample_scatter.R; fill is the per-bin gene count on a log10 scale
SCATTER_FILL <- scale_fill_gradientn(
    colours = c("#5271AE", "#70ACDE", "#F5CC7D", "#FFA660", "#D85B59"),
    trans = "log10", name = "Genes per bin"
)

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

tsv <- read.delim(tsv_path, stringsAsFactors = FALSE)
sample_col <- if ("sample_name" %in% names(tsv)) "sample_name" else if (ncol(tsv) >= 2) 2 else 1
samples <- unique(trimws(as.character(tsv[[sample_col]])))
samples <- samples[!is.na(samples) & nzchar(samples)]
cat(sprintf("Samples from %s: %s\n", basename(tsv_path), paste(samples, collapse = ", ")))

sample_dir_of <- function(s, mod) file.path(base_dir, folder_name, paste0(s, "_INPUT_", mod))

read_count_matrix <- function(path) {
    df <- as.data.frame(read_feather(path))
    ids <- if ("pos" %in% names(df)) as.character(df$pos) else NULL
    m <- as.matrix(df[, setdiff(names(df), "pos"), drop = FALSE])
    storage.mode(m) <- "double"
    rownames(m) <- ids
    m
}

# Per-gene correlation of ShiftFormer's reconstruction with the ground truth, from the
# cache when it is current. Returns a data frame (gene, y) or a character error message.
shiftformer_corr <- function(s, mod, corr_method) {
    sd <- sample_dir_of(s, mod)
    md <- file.path(sd, method)
    cfg_path <- file.path(md, "config.json")
    if (!file.exists(cfg_path)) return(sprintf("config.json missing (%s)", cfg_path))
    cfg <- fromJSON(cfg_path, simplifyVector = FALSE)
    if (!identical(cfg$status, "complete")) return("run not complete")
    out <- cfg$outputs[[corr_method]]
    if (is.null(out) || is.null(out$file)) return(sprintf("no outputs.%s.file in config.json", corr_method))
    rec_path <- file.path(md, out$file)
    if (!file.exists(rec_path)) return(sprintf("reconstruction missing (%s)", rec_path))
    trans <- sub("^.*_reconstruct_trans_by_(.*)_norm_by_.*\\.feather$", "\\1", out$file)
    norm  <- sub("^.*_norm_by_(.*)\\.feather$", "\\1", out$file)

    csv <- file.path(md, "Figures_col", paste0(prefix_for(corr_method), "col_scatter_v1_trans_", trans,
                                               "_norm_", norm, "_v2_trans_", V2_TRANS, "_norm_", V2_NORM, ".csv"))
    if (file.exists(csv) && file.mtime(csv) >= file.mtime(rec_path)) {
        res <- read.csv(csv, stringsAsFactors = FALSE)
    } else {
        other <- if (mod == "ATAC") "RNA" else "ATAC"
        gt  <- read_count_matrix(file.path(sd, paste0(s, "_", other), "Count_Matrix_norm_by_no_norm.feather"))
        inp <- read_count_matrix(file.path(sd, paste0(s, "_", mod),   "Count_Matrix_norm_by_no_norm.feather"))
        rec <- read_count_matrix(rec_path)
        if (!identical(colnames(rec), colnames(gt)) || !identical(rownames(rec), rownames(gt))) {
            return("genes or cells of reconstruction / ground truth differ")
        }
        r_rec  <- col_cor_generic(gt, rec, method = corr_method)
        r_orig <- col_cor_generic(gt, inp, method = corr_method)
        r_rec[is.na(r_rec)]   <- 0
        r_orig[is.na(r_orig)] <- 0
        res <- data.frame(Value = colnames(gt), VAE = unname(r_rec), ORIG = unname(r_orig),
                          stringsAsFactors = FALSE)
        res$residual <- res$ORIG - res$VAE
        res$position <- ifelse(res$ORIG > res$VAE, "above", ifelse(res$ORIG < res$VAE, "below", "on"))
        dir.create(dirname(csv), recursive = TRUE, showWarnings = FALSE)
        write.csv(res, csv, row.names = FALSE)
        cat(sprintf("    computed %s correlation for %s %s -> %s\n", corr_method, s, mod, csv))
    }
    attr(res, "trans") <- trans
    attr(res, "norm") <- norm
    res
}

notes <- character(0)

for (mod in MODALITIES) {
    other <- if (mod == "ATAC") "RNA" else "ATAC"
    rows <- list()
    stats <- list()
    for (s in samples) for (corr_method in corr_methods) {
        px <- prefix_for(corr_method)
        m <- shiftformer_corr(s, mod, corr_method)
        if (is.character(m)) {
            notes <- c(notes, sprintf("[%s] %s %s: %s", corr_method, s, mod, m))
            next
        }
        sf_trans <- attr(m, "trans")
        sf_norm  <- attr(m, "norm")
        m <- data.frame(gene = m$Value, y = m$VAE, stringsAsFactors = FALSE)
        for (bl in BASELINES) {
            bl_csv <- file.path(sample_dir_of(s, mod), bl, "Figures_col",
                                paste0(px, "col_scatter_v1_trans_", V2_TRANS, "_norm_", V2_NORM,
                                       "_v2_trans_", V2_TRANS, "_norm_", V2_NORM, ".csv"))
            if (!file.exists(bl_csv)) {
                notes <- c(notes, sprintf("[%s] %s %s / %s: baseline scatter missing (%s)", corr_method, s, mod, bl, bl_csv))
                next
            }
            b <- read.csv(bl_csv, stringsAsFactors = FALSE)
            j <- inner_join(m, data.frame(gene = b$Value, x = b$VAE, stringsAsFactors = FALSE), by = "gene")
            rows[[length(rows) + 1]] <- data.frame(sample = s, corr_method = corr_method, baseline = bl,
                                                   x = j$x, y = j$y, stringsAsFactors = FALSE)
            stats[[length(stats) + 1]] <- data.frame(
                sample = s, modality = mod, corr_method = corr_method, baseline = bl, sf_trans = sf_trans, sf_norm = sf_norm, n_genes = nrow(j),
                mean_baseline = mean(j$x), mean_method = mean(j$y),
                frac_method_higher = mean(j$y > j$x),
                stringsAsFactors = FALSE)
        }
        cat(sprintf("  %-26s %-4s %s: %s / %s\n", s, mod, corr_method, sf_trans, sf_norm))
    }
    if (length(rows) == 0) {
        cat(sprintf("[skip] no panels for %s\n", mod))
        next
    }
    d  <- bind_rows(rows)
    st <- bind_rows(stats)

    # one facet column per correlation x baseline; the strip names both, Pearson block first
    corr_short <- c(pearson = "Pearson", spearman = "Spearman")
    col_levels <- as.vector(outer(BASELINES, corr_methods, function(b, cm) sprintf("%s\n%s", corr_short[cm], b)))
    add_cols <- function(df) df %>%
        mutate(col = factor(sprintf("%s\n%s", corr_short[corr_method], baseline), levels = col_levels),
               sample = factor(sample, levels = samples))
    d  <- add_cols(d)
    st <- add_cols(st)

    # subtitle: transformation, and per correlation the normalization (per sample when they differ)
    tn <- st %>% distinct(sample, corr_method, sf_trans, sf_norm)
    norm_text <- vapply(corr_methods, function(cm) {
        x <- tn %>% filter(corr_method == cm) %>% arrange(sample)
        if (nrow(x) == 0) return(NA_character_)
        v <- if (n_distinct(x$sf_norm) == 1) x$sf_norm[1] else
             paste(sprintf("%s %s", x$sample, x$sf_norm), collapse = ", ")
        sprintf("%s: %s", corr_short[cm], v)
    }, character(1))
    # two lines so the subtitle fits the narrow figure
    subtitle <- sprintf("%s transformation: %s\nnormalization (rule) \u2014 %s",
                        method_display, paste(unique(tn$sf_trans), collapse = ", "),
                        paste(na.omit(norm_text), collapse = "; "))

    p <- ggplot(d, aes(x = x, y = y)) +
        geom_hex(bins = 45) +
        SCATTER_FILL +
        geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "red", linewidth = 0.4) +
        geom_text(data = st,
                  aes(x = 1, y = AXIS_MIN, label = sprintf("above y=x: %.1f%%", 100 * frac_method_higher)),
                  inherit.aes = FALSE, hjust = 1, vjust = 0, size = 1.9, colour = "grey15") +
        # long sample names are broken at "_" so the row strip is not cut off
        facet_grid(sample ~ col, drop = FALSE,
                   labeller = labeller(sample = function(x) gsub("_", "\n", x))) +
        coord_cartesian(xlim = c(AXIS_MIN, 1), ylim = c(AXIS_MIN, 1)) +
        # no -0.25 tick: at this panel size it collides with the neighbouring panel's "1"
        scale_x_continuous(breaks = c(0, 0.5, 1), labels = c("0", "0.5", "1")) +
        scale_y_continuous(breaks = c(0, 0.5, 1), labels = c("0", "0.5", "1")) +
        labs(
            title = sprintf("%s vs baselines · %s · %s input · %s reference",
                            method_display, folder_name, mod, other),
            subtitle = subtitle,
            x = "Baseline reconstruction (correlation per gene)",
            y = sprintf("%s (correlation per gene)", method_display)
        ) +
        theme_bw(base_size = 8) +
        theme(
            aspect.ratio = 1,
            strip.text.x = element_text(size = 7, face = "bold", lineheight = 1.05),
            strip.text.y = element_text(size = 6, face = "bold", lineheight = 0.95),
            strip.background = element_rect(fill = "white", colour = "grey20", linewidth = 0.3),
            # wider gap between the Pearson and the Spearman block
            panel.spacing.x = unit(c(rep(8, length(BASELINES) - 1), 22, rep(8, length(BASELINES) - 1))[seq_len(length(col_levels) - 1)], "pt"),
            panel.spacing.y = unit(6, "pt"),
            plot.margin = margin(4, 4, 4, 4),
            axis.text = element_text(size = 6),
            panel.grid.minor = element_blank(),
            plot.title = element_text(face = "bold", size = 9),
            plot.subtitle = element_text(size = 7, colour = "grey30"),
            legend.title = element_text(size = 7),
            legend.text = element_text(size = 6)
        )

    stem <- sprintf("%s_%s_%s_baseline_vs_%s_grid", folder_name, method, mod, method)
    png_path <- file.path(out_dir, paste0(stem, ".png"))
    ggsave(png_path, p,
           width  = length(col_levels) * panel_in + 2.2,
           height = length(samples) * panel_in + 1.2,
           dpi = 600, limitsize = FALSE)
    write.csv(st %>% select(-col) %>% mutate(sample = as.character(sample)),
              file.path(out_dir, paste0(stem, ".csv")), row.names = FALSE)
    cat(sprintf("[SAVE] %s\n[SAVE] %s.csv\n", png_path, stem))
}

if (length(notes) > 0) {
    cat("\n=== Notes (panels skipped) ===\n")
    cat(paste0("  ", notes, collapse = "\n"), "\n")
}
