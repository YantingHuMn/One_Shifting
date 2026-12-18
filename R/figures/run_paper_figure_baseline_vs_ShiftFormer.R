# Cross-sample comparison figure: published baselines vs ShiftFormer
#
# Same figures as run_paper_figure_baseline_vs_method.R (scatter grid, threshold-sweep
# curve, 6 x 6 grids, sample wins bar, improvement distribution), but the y axis is the
# ShiftFormer package output instead of an MSE arm at its per-sample best (trans, norm).
# Nothing is selected using the ground truth: ShiftFormer has already fixed the
# transformation and normalization from the input alone (its rule), and wrote one
# reconstruction per correlation method, so each sample has exactly one candidate.
#
# Per sample and correlation method the reconstruction is
#   <sample>_INPUT_<modality>/<method>/<corr>_reconstruct_trans_by_<T>_norm_by_<N>.feather
# named by outputs.<corr>.file in <method>/config.json (status must be "complete").
# It is already reversed to the count scale and clipped at 0 by the package.
# Its per-gene correlation with the ground truth
#   <sample>_INPUT_<modality>/<sample>_<other modality>/Count_Matrix_norm_by_no_norm.feather
# is computed here exactly as run_correlation_scatter_scVI_DCA_Saver.R does for the
# baselines (col_cor_generic, no gene filtering, NA -> 0), together with ORIG = corr(raw
# input, ground truth), and cached as
#   <method>/Figures_col/<d_pearson_|g_spearman_>col_scatter_v1_trans_<T>_norm_<N>_v2_trans_no_trans_norm_no_norm.csv
# The cache is rebuilt when it is older than the reconstruction feather.
#
# Parameter: identical to run_paper_figure_baseline_vs_method.R; method is the folder
#   name of the package output, normally ShiftFormer.
# Output: the same file names, with <method> = ShiftFormer. Row labels carry the
# transformation / normalization ShiftFormer's rule used (marked "rule"), not a best pick.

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
if (length(args) < 5) {
    stop("Usage: Rscript run_paper_figure_baseline_vs_ShiftFormer.R <base_dir> <folder_name> ",
         "<method> <modality> <out_dir> [corr_methods] [tsv_path] [panel_in]")
}
base_dir     <- args[1]
folder_name  <- args[2]
method       <- args[3]
modality     <- toupper(args[4])
out_dir      <- args[5]
corr_methods <- if (length(args) >= 6 && nzchar(args[6])) strsplit(args[6], ",")[[1]] else c("pearson", "spearman")
# tsv_path may be a single path or the comma separated list of every folder's table; in
# the latter case the entry whose file name starts with folder_name is used, unless
# folder_name is itself a comma separated list, when every listed table is read in order.
tsv_path <- if (length(args) >= 7 && nzchar(args[7])) {
    cand <- trimws(strsplit(args[7], ",")[[1]])
    cand <- cand[nzchar(cand)]
    if (length(cand) == 1 || grepl(",", folder_name)) {
        cand
    } else {
        hit <- cand[startsWith(basename(cand), paste0(folder_name, "_"))]
        if (length(hit) != 1) {
            stop("Could not pick a sample table for folder_name '", folder_name,
                 "' out of: ", paste(basename(cand), collapse = ", "))
        }
        hit
    }
} else {
    file.path(base_dir, paste0(folder_name, "_input_sample_pairs.tsv"))
}
panel_in     <- if (length(args) >= 8 && nzchar(args[8])) as.numeric(args[8]) else 2.0
min_n        <- if (length(args) >= 9 && nzchar(args[9])) as.integer(args[9]) else 20L

if (!modality %in% c("RNA", "ATAC")) stop("modality must be RNA or ATAC, got: ", modality)

BASELINES <- c("scVI", "DCA", "SAVER")
DATA_MODE <- "v1_recon_reverse_trans_norm"
MODE_SUFFIX <- "v1_raw__v2_raw__recon_revtrans_revnorm"
V2_TRANS <- "no_trans"
V2_NORM  <- "no_norm"
AXIS_MIN <- -0.2
THRESHOLDS <- seq(AXIS_MIN, 1.0, by = 0.02)

# d_ for pearson, g_ for spearman -- matches file_prefix in both correlation scripts
prefix_for <- function(corr_method) {
    switch(corr_method,
           pearson  = "d_pearson_",
           spearman = "g_spearman_",
           stop("corr_method must be pearson or spearman, got: ", corr_method))
}

# display names for figure text only; method values and file names are unchanged
method_display <- switch(method, VAE = "VAE", DCA_mse = "DCA-MSE",
                         Transformer_denoise = "Transformer",
                         ShiftFormer = "ShiftFormer", method)
corr_display <- function(corr_method) {
    switch(corr_method, pearson = "Pearson Correlation", spearman = "Spearman Correlation", corr_method)
}
# gradient colours from sample_scatter.R; fill is the per-bin gene count on a log10 scale
SCATTER_FILL <- scale_fill_gradientn(
    colours = c("#5271AE", "#70ACDE", "#F5CC7D", "#FFA660", "#D85B59"),
    trans = "log10", name = "Genes per bin"
)
SCATTER_SCALE <- 0.6   # scatter panels are drawn at 0.6 x panel_in; the curve keeps panel_in
# in-panel sample label: a long sample name is wrapped at "_" so it fits the smaller panel;
# the trans / norm and sparsity lines below it are left as they are
wrap_panel_label <- function(lab, width = 18) {
    vapply(lab, function(one) {
        parts <- strsplit(one, "\n", fixed = TRUE)[[1]]
        tokens <- strsplit(parts[1], "(?<=_)", perl = TRUE)[[1]]
        lines <- character(0); cur <- ""
        for (tk in tokens) {
            if (nchar(cur) > 0 && nchar(cur) + nchar(tk) > width) {
                lines <- c(lines, cur); cur <- tk
            } else {
                cur <- paste0(cur, tk)
            }
        }
        paste(c(lines, cur, parts[-1]), collapse = "\n")
    }, character(1), USE.NAMES = FALSE)
}

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# ------------------------------------------------------------------ sample table
samples <- character(0)
for (tsv_file in tsv_path) {
    if (!file.exists(tsv_file)) stop("Sample table not found: ", tsv_file)
    tsv <- read.delim(tsv_file, stringsAsFactors = FALSE)
    if (ncol(tsv) < 1) stop("Sample table has no columns: ", tsv_file)
    sample_col <- if ("sample_name" %in% names(tsv)) "sample_name" else if (ncol(tsv) >= 2) 2 else 1
    samples <- c(samples, trimws(as.character(tsv[[sample_col]])))
}
samples <- unique(samples[!is.na(samples) & nzchar(samples)])
if (length(samples) == 0) stop("No sample names in ", paste(tsv_path, collapse = ", "))
cat(sprintf("Samples from %s: %d\n", paste(basename(tsv_path), collapse = ", "), length(samples)))

other_modality <- if (modality == "ATAC") "RNA" else "ATAC"

# ------------------------------------------------------------------ locate each sample
# folder_name may be a comma separated search scope. A sample lives in the folder whose
# <folder>/<sample>_INPUT_<modality> directory actually exists; the sample table is never
# used to infer the folder. A sample found in no folder, or in more than one, is reported
# and left out rather than guessed.
folder_scope <- trimws(strsplit(folder_name, ",")[[1]])
folder_scope <- unique(folder_scope[nzchar(folder_scope)])
folder_of <- setNames(rep(NA_character_, length(samples)), samples)
loc_notes <- character(0)
for (s in samples) {
    cand_dirs <- file.path(base_dir, folder_scope, paste0(s, "_INPUT_", modality))
    found <- dir.exists(cand_dirs)
    if (sum(found) == 1) {
        folder_of[[s]] <- folder_scope[found]
    } else if (sum(found) == 0) {
        loc_notes <- c(loc_notes, sprintf("%s: sample directory not found; searched: %s",
                                          s, paste(cand_dirs, collapse = " | ")))
    } else {
        loc_notes <- c(loc_notes, sprintf("%s: ambiguous, the sample directory exists in more than one folder (%s); not used: %s",
                                          s, paste(folder_scope[found], collapse = ", "),
                                          paste(cand_dirs[found], collapse = " | ")))
    }
}
for (msg in loc_notes) cat(sprintf("[warn] %s\n", msg))
samples <- samples[!is.na(folder_of[samples])]
if (length(samples) == 0) stop("No sample directory was found for any sample under: ", paste(folder_scope, collapse = ", "))
cat(sprintf("Samples located: %d\n", length(samples)))

# ------------------------------------------------------------------ sparsity (optional)
# <folder>_sparsity.csv carries one row per (dataset, sample_name, data_type). The row for
# a sample is found by matching those three key columns by name -- never by row position,
# and never by assuming the input modality comes first. An absent file, an absent sample,
# or an unusable table costs the label only; the figures are still produced.
sparsity_of <- setNames(numeric(0), character(0))
folder_name_all <- folder_name
for (folder_name in unique(folder_of[samples])) {
sparsity_csv <- file.path(base_dir, folder_name, paste0(folder_name, "_sparsity.csv"))
KEY_COLS <- c("dataset", "sample_name", "data_type", "sparsity")

if (!file.exists(sparsity_csv)) {
    cat(sprintf("[warn] no sparsity table at %s; labels will omit sparsity\n", sparsity_csv))
} else {
    sp <- tryCatch(
        read.csv(sparsity_csv, stringsAsFactors = FALSE, row.names = NULL, check.names = FALSE),
        error = function(e) {
            cat(sprintf("[warn] could not read %s (%s); labels will omit sparsity\n",
                        basename(sparsity_csv), conditionMessage(e)))
            NULL
        })

    if (!is.null(sp) && !all(KEY_COLS %in% names(sp))) {
        cat(sprintf("[warn] %s lacks %s (has: %s); labels will omit sparsity\n",
                    basename(sparsity_csv),
                    paste(setdiff(KEY_COLS, names(sp)), collapse = " / "),
                    paste(names(sp), collapse = ", ")))
        sp <- NULL
    }

    if (!is.null(sp)) {
        ds <- toupper(trimws(as.character(sp$dataset)))
        dt <- toupper(trimws(as.character(sp$data_type)))
        sn <-         trimws(as.character(sp$sample_name))

        # When a data row carries a different number of fields than the header, read.csv
        # shifts every value one column over, so data_type ends up holding sample names.
        # Reject the table in that case rather than keying off misaligned values.
        if (!any(dt %in% c("RNA", "ATAC"))) {
            cat(sprintf("[warn] data_type in %s holds none of RNA / ATAC (saw: %s) -- the header and the data rows probably disagree on field count, so the columns are shifted; labels will omit sparsity\n",
                        basename(sparsity_csv), paste(utils::head(unique(dt), 4), collapse = ", ")))
        } else {
            hit <- which(dt == modality & ds == toupper(folder_name))
            if (length(hit) == 0) {
                cat(sprintf("[warn] %s has no dataset == %s and data_type == %s rows; labels will omit sparsity\n",
                            basename(sparsity_csv), folder_name, modality))
            } else {
                dup <- sn[hit][duplicated(sn[hit])]
                if (length(dup) > 0) {
                    cat(sprintf("[warn] %s has more than one %s / %s row for: %s -- the first of each is used\n",
                                basename(sparsity_csv), folder_name, modality,
                                paste(unique(dup), collapse = ", ")))
                    hit <- hit[!duplicated(sn[hit])]
                }
                sparsity_of <- c(sparsity_of, setNames(as.numeric(sp$sparsity[hit]), sn[hit]))
                cat(sprintf("Sparsity table: %d rows matched dataset == %s and data_type == %s in %s\n",
                            length(hit), folder_name, modality, basename(sparsity_csv)))
                missing_sp <- setdiff(samples[folder_of[samples] == folder_name], names(sparsity_of))
                if (length(missing_sp) > 0) {
                    cat(sprintf("[warn] no %s sparsity row for: %s\n",
                                modality, paste(missing_sp, collapse = ", ")))
                }
            }
        }
    }
}
}
folder_name <- folder_name_all

sample_dir_of <- function(s) file.path(base_dir, folder_of[[s]], paste0(s, "_INPUT_", modality))
method_dir_of <- function(s) file.path(sample_dir_of(s), method)

# ------------------------------------------------------------------ ShiftFormer output
# The one reconstruction ShiftFormer wrote for this correlation method, as named in its
# config.json. Returns list(path, trans, norm, source) or a character error message.
shiftformer_output <- function(s, corr_method) {
    cfg_path <- file.path(method_dir_of(s), "config.json")
    if (!file.exists(cfg_path)) return(sprintf("config.json missing (%s)", cfg_path))
    cfg <- tryCatch(fromJSON(cfg_path, simplifyVector = FALSE), error = function(e) NULL)
    if (is.null(cfg)) return(sprintf("config.json unreadable (%s)", cfg_path))
    if (!identical(cfg$status, "complete")) {
        return(sprintf("run not complete (status: %s)", if (is.null(cfg$status)) "none" else cfg$status))
    }
    out <- cfg$outputs[[corr_method]]
    if (is.null(out) || is.null(out$file)) return(sprintf("no outputs.%s.file in config.json", corr_method))
    path <- file.path(method_dir_of(s), out$file)
    if (!file.exists(path)) return(sprintf("reconstruction missing (%s)", path))
    trans <- sub("^.*_reconstruct_trans_by_(.*)_norm_by_.*\\.feather$", "\\1", out$file)
    norm  <- if (!is.null(out$normalization)) as.character(out$normalization) else
             sub("^.*_norm_by_(.*)\\.feather$", "\\1", out$file)
    list(path = path, trans = trans, norm = norm,
         source = if (is.null(out$normalization_source)) NA_character_ else out$normalization_source)
}

# Read a count feather as a numeric matrix with the cell id ("pos") as row names.
read_count_matrix <- function(path) {
    df <- as.data.frame(read_feather(path))
    ids <- if ("pos" %in% names(df)) as.character(df$pos) else NULL
    df <- df[, setdiff(names(df), "pos"), drop = FALSE]
    m <- as.matrix(df)
    storage.mode(m) <- "double"
    rownames(m) <- ids
    m
}

# Per-gene correlation of the ShiftFormer reconstruction (VAE column, kept for format
# parity with the baseline CSVs) and of the raw input (ORIG) with the ground truth.
# Mirrors run_correlation_scatter_scVI_DCA_Saver.R: no gene filter, NA -> 0.
shiftformer_corr <- function(s, sf, corr_method) {
    out_dir_s <- file.path(method_dir_of(s), "Figures_col")
    csv <- file.path(out_dir_s, paste0(prefix_for(corr_method), "col_scatter_v1_trans_", sf$trans,
                                       "_norm_", sf$norm, "_v2_trans_", V2_TRANS,
                                       "_norm_", V2_NORM, ".csv"))
    if (file.exists(csv) && file.mtime(csv) >= file.mtime(sf$path)) {
        return(read.csv(csv, stringsAsFactors = FALSE))
    }

    gt_path <- file.path(sample_dir_of(s), paste0(s, "_", other_modality), "Count_Matrix_norm_by_no_norm.feather")
    in_path <- file.path(sample_dir_of(s), paste0(s, "_", modality),       "Count_Matrix_norm_by_no_norm.feather")
    for (p in c(gt_path, in_path)) if (!file.exists(p)) return(sprintf("matrix missing (%s)", p))

    gt  <- read_count_matrix(gt_path)
    inp <- read_count_matrix(in_path)
    rec <- read_count_matrix(sf$path)
    if (!identical(colnames(rec), colnames(gt)) || !identical(colnames(inp), colnames(gt))) {
        return("gene columns of reconstruction / input / ground truth differ")
    }
    if (!identical(dim(rec), dim(gt)) || !identical(dim(inp), dim(gt))) {
        return("matrix dimensions of reconstruction / input / ground truth differ")
    }
    if (!is.null(rownames(gt)) && (!identical(rownames(rec), rownames(gt)) || !identical(rownames(inp), rownames(gt)))) {
        return("cell order (pos) of reconstruction / input / ground truth differs")
    }

    r_rec  <- col_cor_generic(gt, rec, method = corr_method)
    r_orig <- col_cor_generic(gt, inp, method = corr_method)
    r_rec[is.na(r_rec)]   <- 0
    r_orig[is.na(r_orig)] <- 0
    res <- data.frame(Value = colnames(gt), VAE = unname(r_rec), ORIG = unname(r_orig),
                      stringsAsFactors = FALSE)
    res$residual <- res$ORIG - res$VAE
    res$position <- ifelse(res$ORIG > res$VAE, "above", ifelse(res$ORIG < res$VAE, "below", "on"))

    dir.create(out_dir_s, recursive = TRUE, showWarnings = FALSE)
    write.csv(res, csv, row.names = FALSE)
    cat(sprintf("    computed %s correlation for %s -> %s\n", corr_method, s, csv))
    res
}

# ------------------------------------------------------------------ gather
notes <- loc_notes
panel_rows <- list()
stat_rows  <- list()

for (corr_method in corr_methods) {
    px <- prefix_for(corr_method)
    cat(sprintf("\n================ %s ================\n", corr_method))

    for (s in samples) {
        sf <- shiftformer_output(s, corr_method)
        if (is.character(sf)) {
            notes <- c(notes, sprintf("[%s] %s: %s", corr_method, s, sf))
            next
        }
        m <- tryCatch(shiftformer_corr(s, sf, corr_method),
                      error = function(e) sprintf("correlation failed: %s", conditionMessage(e)))
        if (is.character(m)) {
            notes <- c(notes, sprintf("[%s] %s: %s", corr_method, s, m))
            next
        }
        if (!all(c("Value", "VAE", "ORIG") %in% names(m))) {
            notes <- c(notes, sprintf("[%s] %s: unexpected columns in the ShiftFormer correlation CSV", corr_method, s))
            next
        }
        m <- m %>% select(gene = Value, y = VAE, orig_method = ORIG)

        for (bl in BASELINES) {
            bl_csv <- file.path(sample_dir_of(s), bl, "Figures_col",
                                paste0(px, "col_scatter_v1_trans_", V2_TRANS, "_norm_", V2_NORM,
                                       "_v2_trans_", V2_TRANS, "_norm_", V2_NORM, ".csv"))
            if (!file.exists(bl_csv)) {
                notes <- c(notes, sprintf("[%s] %s / %s: baseline scatter missing (%s)",
                                          corr_method, s, bl, bl_csv))
                next
            }
            b <- read.csv(bl_csv, stringsAsFactors = FALSE)
            if (!all(c("Value", "VAE", "ORIG") %in% names(b))) {
                notes <- c(notes, sprintf("[%s] %s / %s: unexpected columns in %s",
                                          corr_method, s, bl, basename(bl_csv)))
                next
            }
            b <- b %>% select(gene = Value, x = VAE, orig_baseline = ORIG)

            j <- inner_join(m, b, by = "gene")
            if (nrow(j) == 0) {
                notes <- c(notes, sprintf("[%s] %s / %s: no genes in common", corr_method, s, bl))
                next
            }
            # Both ORIG columns are corr(raw input, raw ground truth) and should agree;
            # a large gap means the two arms were not evaluated on the same matrices.
            orig_gap <- max(abs(j$orig_method - j$orig_baseline))
            if (orig_gap > 1e-6) {
                notes <- c(notes, sprintf("[%s] %s / %s: input-vs-ground-truth correlation differs between the two files by up to %.4g",
                                          corr_method, s, bl, orig_gap))
            }

            panel_rows[[length(panel_rows) + 1]] <- data.frame(
                corr_method = corr_method, sample = s, baseline = bl,
                x = j$x, y = j$y, stringsAsFactors = FALSE)

            stat_rows[[length(stat_rows) + 1]] <- data.frame(
                corr_method = corr_method, sample = s, baseline = bl,
                sf_trans = sf$trans, sf_norm = sf$norm, sf_norm_source = sf$source,
                n_genes = nrow(j),
                mean_baseline = mean(j$x), mean_method = mean(j$y),
                mean_diff = mean(j$y - j$x),
                frac_method_higher = mean(j$y > j$x),
                orig_max_gap = orig_gap,
                stringsAsFactors = FALSE)
        }
        cat(sprintf("  %-34s ShiftFormer: %-14s / %-8s (%s)\n", s, sf$trans, sf$norm, sf$source))
    }
}

if (length(panel_rows) == 0) stop("Nothing to plot: no (sample, baseline) pair had both files.")
dat   <- bind_rows(panel_rows)
stats <- bind_rows(stat_rows)

# ------------------------------------------------------------------ threshold sweep
# At threshold t keep only the genes whose correlation is >= t for BOTH arms, i.e. the
# quadrant up and to the right of (t, t) on the diagonal, then report what fraction of
# them sit above y = x. n_genes falls as t rises, so the curve is cut off once fewer than
# min_n genes remain rather than left to swing on a handful of points.
sweep_one <- function(x, y) {
    n_kept <- integer(length(THRESHOLDS))
    n_above <- integer(length(THRESHOLDS))
    for (i in seq_along(THRESHOLDS)) {
        sel <- x >= THRESHOLDS[i] & y >= THRESHOLDS[i]
        n_kept[i]  <- sum(sel)
        n_above[i] <- sum(y[sel] > x[sel])
    }
    data.frame(threshold = THRESHOLDS, n_kept = n_kept, n_above = n_above,
               pct_above = ifelse(n_kept > 0, 100 * n_above / n_kept, NA_real_),
               stringsAsFactors = FALSE)
}

curves <- dat %>%
    group_by(corr_method, sample, baseline) %>%
    group_modify(~ sweep_one(.x$x, .x$y)) %>%
    ungroup() %>%
    mutate(enough = n_kept >= min_n)

cat(sprintf("\nThreshold sweep: %d thresholds from %.2f to %.2f, curve cut below %d genes\n",
            length(THRESHOLDS), min(THRESHOLDS), max(THRESHOLDS), min_n))

# ------------------------------------------------------------------ plot
use_hexbin <- requireNamespace("hexbin", quietly = TRUE)

for (corr_method in corr_methods) {
    d <- dat   %>% filter(corr_method == !!corr_method)
    st <- stats %>% filter(corr_method == !!corr_method)
    if (nrow(d) == 0) {
        cat(sprintf("[skip] no panels for %s\n", corr_method))
        next
    }

    cv <- curves %>% filter(corr_method == !!corr_method)

    # Row order follows the sample table; the strip carries ShiftFormer's rule trans / norm and,
    # when the sparsity table supplied one, the input modality's sparsity.
    row_label <- st %>%
        group_by(sample) %>%
        summarise(sf_trans = first(sf_trans), sf_norm = first(sf_norm), .groups = "drop") %>%
        mutate(sparsity = unname(sparsity_of[sample]),
               lab = sprintf("%s\n%s / %s (rule)%s", sample, sf_trans, sf_norm,
                             ifelse(is.na(sparsity), "", sprintf("\nsparsity: %.4f", sparsity))))
    lab_of <- setNames(row_label$lab, row_label$sample)
    ord <- samples[samples %in% names(lab_of)]

    d  <- d  %>% mutate(row = factor(unname(lab_of[sample]), levels = unname(lab_of[ord])),
                        baseline = factor(baseline, levels = BASELINES))
    st <- st %>% mutate(row = factor(unname(lab_of[sample]), levels = unname(lab_of[ord])),
                        baseline = factor(baseline, levels = BASELINES))
    cv <- cv %>% mutate(row = factor(unname(lab_of[sample]), levels = unname(lab_of[ord])),
                        baseline = factor(baseline, levels = BASELINES))

    column_stats <- st %>%
        filter(n_genes > 0, is.finite(frac_method_higher)) %>%
        group_by(baseline) %>%
        summarise(
            n_above = sum(frac_method_higher > 0.5),
            n_valid = n(),
            .groups = "drop"
        )

    baseline_labels <- setNames(
        sprintf(
            "%s\n%d/%d samples\n>50%% above y=x",
            column_stats$baseline,
            column_stats$n_above,
            column_stats$n_valid
        ),
        as.character(column_stats$baseline)
    )

    p <- ggplot(d, aes(x = x, y = y))
    if (use_hexbin) p <- p + geom_hex(bins = 45) else p <- p + geom_bin_2d(bins = 45)

    p <- p +
        SCATTER_FILL +
        geom_abline(slope = 1, intercept = 0, linetype = "dashed",
                    colour = "red", linewidth = 0.4) +
        # sample information top left, the above-y=x share bottom right: both corners lie
        # off the diagonal, where the genes concentrate
        geom_text(data = st,
                  aes(x = AXIS_MIN, y = 1, label = wrap_panel_label(as.character(row))),
                  inherit.aes = FALSE, hjust = 0, vjust = 1,
                  size = 1.9, lineheight = 0.95, colour = "grey15") +
        geom_text(data = st,
                  aes(x = 1, y = AXIS_MIN,
                      label = sprintf("above y=x: %.1f%%", 100 * frac_method_higher)),
                  inherit.aes = FALSE, hjust = 1, vjust = 0,
                  size = 1.9, colour = "grey15") +
        facet_grid(
            row ~ baseline,
            labeller = labeller(baseline = as_labeller(baseline_labels))
        ) +
        coord_cartesian(xlim = c(AXIS_MIN, 1), ylim = c(AXIS_MIN, 1)) +
        scale_x_continuous(breaks = c(-0.25, 0, 0.5, 1), labels = c("-0.25", "0", "0.5", "1")) +
        scale_y_continuous(breaks = c(-0.25, 0, 0.5, 1), labels = c("-0.25", "0", "0.5", "1")) +
        labs(
            title = sprintf("%s vs baselines \u00b7 %s input \u00b7 %s reference \u00b7 %s",
                            method_display, modality, other_modality, corr_display(corr_method)),
            x = sprintf("Baseline reconstruction (%s)", corr_display(corr_method)),
            y = sprintf("%s (%s)", method_display, corr_display(corr_method))
        ) +
        theme_bw(base_size = 8) +
        theme(
            strip.text.y = element_blank(),
            strip.text.x = element_text(size = 7, face = "bold", lineheight = 1.05),
            aspect.ratio = 1,
            # x gap holds the "1" and "-0.25" tick labels of neighbouring panels apart
            panel.spacing.x = unit(8, "pt"),
            panel.spacing.y = unit(4, "pt"),
            plot.margin = margin(4, 4, 4, 4),
            axis.text = element_text(size = 6),
            panel.grid.minor = element_blank(),
            plot.title = element_text(face = "bold", size = 9),
            legend.position = "right",
            legend.title = element_text(size = 7),
            legend.text = element_text(size = 6)
        )

    n_rows <- length(levels(d$row))
    stem <- sprintf("%s_%s_%s_%s_baseline_vs_%s", folder_name, method, modality, corr_method, method)
    png_path <- file.path(out_dir, paste0(stem, ".png"))
    csv_path <- file.path(out_dir, paste0(stem, ".csv"))

    ggsave(png_path, p,
           width  = 3 * SCATTER_SCALE * panel_in + 1.45,
           height = n_rows * SCATTER_SCALE * panel_in + 0.9,
           dpi = 200, limitsize = FALSE)
    write.csv(st %>% select(-row), csv_path, row.names = FALSE)
    cat(sprintf("\n[SAVE] %s  (%d rows x 3)\n[SAVE] %s\n", png_path, n_rows, csv_path))

    # ---- threshold sweep figure, same grid ----
    cv_plot <- cv %>% filter(enough)
    if (nrow(cv_plot) == 0) {
        cat(sprintf("[skip] threshold sweep for %s: no panel keeps %d genes at any threshold\n",
                    corr_method, min_n))
    } else {
        q <- ggplot(cv_plot, aes(x = threshold, y = pct_above)) +
            geom_hline(yintercept = 50, linetype = "dotted", colour = "grey40", linewidth = 0.4) +
            geom_line(linewidth = 0.6, colour = "#31688e") +
            geom_point(size = 0.5, colour = "#31688e") +
            facet_grid(row ~ baseline, switch = "y") +
            coord_cartesian(xlim = c(AXIS_MIN, 1), ylim = c(0, 100)) +
            scale_x_continuous(breaks = c(-0.25, 0, 0.5, 1)) +
            labs(
                title = sprintf("%s  |  input modality: %s  |  %s correlation per gene",
                                folder_name, modality, corr_method),
                subtitle = sprintf("a gene is kept at threshold t only when its correlation is >= t for BOTH the baseline and %s\ny is the percentage of the kept genes above y = x, i.e. reconstructed closer to the ground truth by %s\ncurve truncated where fewer than %d genes remain; the dotted line at 50%% is parity",
                                   method, method, min_n),
                x = sprintf("correlation threshold t  (gene kept when baseline >= t and %s >= t)", method),
                y = sprintf("percentage of retained genes above y = x  (%s better)", method)
            ) +
            theme_bw(base_size = 9) +
            theme(
                strip.text.y.left = element_text(angle = 0, size = 6.5, lineheight = 1.1),
                strip.text.x = element_text(size = 10, face = "bold"),
                strip.placement = "outside",
                panel.grid.minor = element_blank(),
                plot.title = element_text(face = "bold"),
                plot.subtitle = element_text(size = 7.5, colour = "grey30"),
                legend.position = "none"
            )

        curve_png <- file.path(out_dir, paste0(stem, "_curve.png"))
        curve_csv <- file.path(out_dir, paste0(stem, "_curve.csv"))
        ggsave(curve_png, q,
               width  = 3 * panel_in + 1.2,
               height = n_rows * panel_in + 1.9,
               dpi = 200, limitsize = FALSE)
        write.csv(cv %>% select(-row), curve_csv, row.names = FALSE)
        cat(sprintf("[SAVE] %s  (%d rows x 3)\n[SAVE] %s\n", curve_png, n_rows, curve_csv))
    }

    # ---- one 4 x 8 grid (4 rows, 8 columns) per baseline, same data and styling as the long scatter ----
    # Every panel is one sample, in the row order of the long scatter. Fewer than 32
    # samples leaves the remaining cells blank; more than 32 is split into pages in the
    # same order, so no sample is dropped.
    PANELS_PER_PAGE <- 32L
    for (bl in BASELINES) {
        d_bl  <- d  %>% filter(baseline == bl)
        st_bl <- st %>% filter(baseline == bl)
        if (nrow(d_bl) == 0) {
            cat(sprintf("[skip] 4x8 grid for %s / %s: no panels\n", corr_method, bl))
            next
        }
        ord_bl <- ord[ord %in% unique(st_bl$sample)]
        cs <- column_stats %>% filter(baseline == bl)
        n_above_bl <- if (nrow(cs) == 1) cs$n_above[1] else 0L
        n_valid_bl <- if (nrow(cs) == 1) cs$n_valid[1] else 0L
        pages <- split(ord_bl, ceiling(seq_along(ord_bl) / PANELS_PER_PAGE))

        for (pg in seq_along(pages)) {
            keep <- pages[[pg]]
            # facet_wrap ignores nrow once the panels fit in fewer rows, so the unused
            # cells of the 4 x 8 page are held open by empty factor levels. They are
            # distinct blank strings, which keeps them unique and leaves the strip blank.
            lev  <- unname(lab_of[keep])
            if (length(lev) < PANELS_PER_PAGE) {
                lev <- c(lev, vapply(seq_len(PANELS_PER_PAGE - length(lev)),
                                     function(k) strrep(" ", k), character(1)))
            }
            dp  <- d_bl  %>% filter(sample %in% keep) %>%
                mutate(row = factor(unname(lab_of[sample]), levels = lev))
            stp <- st_bl %>% filter(sample %in% keep) %>%
                mutate(row = factor(unname(lab_of[sample]), levels = lev))

            g <- ggplot(dp, aes(x = x, y = y))
            if (use_hexbin) g <- g + geom_hex(bins = 45) else g <- g + geom_bin_2d(bins = 45)

            # the diagonal is drawn only in the occupied cells, so a padding cell stays
            # empty instead of looking like a sample whose panel happens to have no points
            ab <- data.frame(row = factor(unname(lab_of[keep]), levels = lev),
                             slope = 1, intercept = 0)

            g <- g +
                SCATTER_FILL +
                geom_abline(data = ab, aes(slope = slope, intercept = intercept),
                            inherit.aes = FALSE, linetype = "dashed",
                            colour = "red", linewidth = 0.4) +
                geom_text(data = stp,
                          aes(x = AXIS_MIN, y = 1, label = wrap_panel_label(as.character(row))),
                          inherit.aes = FALSE, hjust = 0, vjust = 1,
                          size = 1.7, lineheight = 0.95, colour = "grey15") +
                geom_text(data = stp,
                          aes(x = 1, y = AXIS_MIN,
                              label = sprintf("above y=x: %.1f%%", 100 * frac_method_higher)),
                          inherit.aes = FALSE, hjust = 1, vjust = 0,
                          size = 1.7, colour = "grey15") +
                facet_wrap(~ row, ncol = 8, drop = FALSE) +
                coord_cartesian(xlim = c(AXIS_MIN, 1), ylim = c(AXIS_MIN, 1)) +
                scale_x_continuous(breaks = c(-0.25, 0, 0.5, 1), labels = c("-0.25", "0", "0.5", "1")) +
                scale_y_continuous(breaks = c(-0.25, 0, 0.5, 1), labels = c("-0.25", "0", "0.5", "1")) +
                labs(
                    title = sprintf("%s vs %s \u00b7 %s input \u00b7 %s reference \u00b7 %s%s",
                                    method_display, bl, modality, other_modality, corr_display(corr_method),
                                    if (length(pages) > 1) sprintf(" \u00b7 page %d of %d", pg, length(pages)) else ""),
                    x = sprintf("%s (%s)", bl, corr_display(corr_method)),
                    y = sprintf("%s (%s)", method_display, corr_display(corr_method))
                ) +
                theme_bw(base_size = 8) +
                theme(
                    aspect.ratio = 1,
                    strip.text = element_blank(),
                    strip.background = element_blank(),
                    panel.spacing.x = unit(8, "pt"),
                    panel.spacing.y = unit(4, "pt"),
                    plot.margin = margin(4, 4, 4, 4),
                    # eight columns leave little room per panel, so the shared tick labels
                    # are shrunk rather than the breaks changed
                    axis.text = element_text(size = 5.5),
                    panel.grid.minor = element_blank(),
                    plot.title = element_text(face = "bold", size = 9),
                    legend.position = "right",
                    legend.title = element_text(size = 7),
                    legend.text = element_text(size = 6)
                )

            sq_png <- file.path(out_dir, sprintf("%s_%s_square_4x8%s.png", stem, bl,
                                                 if (length(pages) > 1) sprintf("_page%d", pg) else ""))
            ggsave(sq_png, g,
                   width  = 8 * SCATTER_SCALE * panel_in + 1.3,
                   height = 4 * SCATTER_SCALE * panel_in + 0.8,
                   dpi = 200, limitsize = FALSE)
            cat(sprintf("[SAVE] %s  (%d panels)\n", sq_png, length(keep)))
        }
    }
}

# ------------------------------------------------------------------ sample wins bar
# One figure, six bars: each correlation x baseline, counting SAMPLES rather than genes.
# Built from the same `stats` rows and the same validity filter as the scatter column
# titles, so the two always agree; the threshold-sweep curves are not used here. A sample
# with no usable result for a baseline is absent from `stats` and is therefore not counted
# in either colour rather than counted as a loss.
win_rows <- stats %>%
    filter(n_genes > 0, is.finite(frac_method_higher))

if (nrow(win_rows) == 0) {
    cat("\n[skip] sample wins bar: no (sample, baseline) pair had a usable result\n")
} else {
    OUT_LEVELS <- c(sprintf("%s above y=x in >50%% of genes", method),
                    sprintf("%s at or below 50%%", method))
    win_stats <- win_rows %>%
        mutate(outcome = ifelse(frac_method_higher > 0.5, OUT_LEVELS[1], OUT_LEVELS[2])) %>%
        count(corr_method, baseline, outcome, name = "n_samples") %>%
        mutate(corr_method = factor(corr_method, levels = corr_methods),
               baseline    = factor(baseline, levels = BASELINES),
               outcome     = factor(outcome, levels = OUT_LEVELS))
    bar_totals <- win_stats %>%
        group_by(corr_method, baseline) %>%
        summarise(n_valid = sum(n_samples), .groups = "drop")
    # unique samples behind the bars; per-bar totals are drawn only when a bar has fewer
    n_samples_total <- n_distinct(win_rows$sample)
    show_totals <- any(bar_totals$n_valid != n_samples_total)

    # facet_wrap leaves scales fixed, so both correlations share one sample-count axis.
    bar <- ggplot(win_stats, aes(x = baseline, y = n_samples, fill = outcome)) +
        geom_col(width = 0.62) +
        geom_text(aes(label = n_samples), position = position_stack(vjust = 0.5),
                  size = 3, colour = "white", fontface = "bold") +
        { if (show_totals)
              geom_text(data = bar_totals, aes(x = baseline, y = n_valid, label = n_valid),
                        inherit.aes = FALSE, vjust = -0.6, size = 3, colour = "grey20") } +
        scale_fill_manual(values = setNames(c("#8AA6CE", "#E3AEBE"), OUT_LEVELS),
                          labels = c("Improved in >50% of genes", "Improved in \u226450% of genes"),
                          name = NULL) +
        scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
        facet_wrap(~ corr_method, nrow = 1,
                   labeller = as_labeller(function(x) vapply(as.character(x), corr_display, character(1)))) +
        labs(
            title = sprintf("%s vs Baseline Methods", method_display),
            subtitle = sprintf("%s input \u00b7 %s reference \u00b7 %d samples", modality, other_modality, n_samples_total),
            x = NULL,
            y = "Number of samples"
        ) +
        theme_bw(base_size = 9) +
        theme(
            strip.text = element_text(size = 10, face = "bold"),
            strip.background = element_rect(fill = "white", colour = "grey20", linewidth = 0.3),
            panel.border = element_rect(fill = NA, colour = "grey20", linewidth = 0.3),
            panel.background = element_rect(fill = "white", colour = NA),
            panel.grid.major.y = element_line(colour = "grey90", linewidth = 0.3),
            panel.spacing.x = unit(12, "pt"),
            panel.grid.minor = element_blank(),
            panel.grid.major.x = element_blank(),
            plot.title = element_text(face = "bold"),
            plot.subtitle = element_text(size = 7.5, colour = "grey30"),
            legend.position = "bottom",
            legend.margin = margin(0, 0, 0, 0),
            legend.box.spacing = unit(2, "pt"),
            plot.margin = margin(4, 6, 4, 4)
        )

    bar_stem <- sprintf("%s_%s_%s_sample_wins_bar", folder_name, method, modality)
    bar_png  <- file.path(out_dir, paste0(bar_stem, ".png"))
    bar_csv  <- file.path(out_dir, paste0(bar_stem, ".csv"))
    ggsave(bar_png, bar, width = 5.7, height = 3.45, dpi = 200, limitsize = FALSE)
    write.csv(win_stats %>%
                  left_join(bar_totals, by = c("corr_method", "baseline")) %>%
                  arrange(corr_method, baseline, outcome),
              bar_csv, row.names = FALSE)
    cat(sprintf("\n[SAVE] %s\n[SAVE] %s\n", bar_png, bar_csv))
}

# ------------------------------------------------------------------ sample improvement distributions
# Each observation is one sample's percentage of genes above y = x, not a gene.
distribution_rows <- win_rows %>%
    transmute(corr_method = factor(corr_method, levels = corr_methods),
              sample = sample, baseline = factor(baseline, levels = BASELINES),
              pct_genes_improved = 100 * frac_method_higher)

if (nrow(distribution_rows) == 0) {
    cat("\n[skip] sample distributions: no usable results\n")
} else {
    density_rows <- distribution_rows %>%
        group_by(corr_method, baseline) %>%
        filter(n() >= 2) %>%
        ungroup()

    if (nrow(density_rows) == 0) {
        cat("\n[skip] sample distributions: density estimation needs at least two samples per group\n")
    } else {
        distribution_colours <- setNames(c("#FADADD", "#BFD7EA", "#A7D7A1"), BASELINES)
        distribution <- ggplot(density_rows,
                               aes(x = pct_genes_improved, fill = baseline, colour = baseline)) +
            # Common bandwidth in percentage points; reflection respects the 0--100 bounds.
            geom_density(alpha = 0.4, position = "identity", linewidth = 0.5,
                         bw = 5, bounds = c(0, 100)) +
            geom_vline(xintercept = 50, linetype = "dashed", colour = "grey45", linewidth = 0.4) +
            scale_fill_manual(values = distribution_colours, drop = FALSE, name = "Baseline") +
            scale_colour_manual(values = distribution_colours, drop = FALSE, name = "Baseline") +
            scale_x_continuous(limits = c(0, 100), breaks = seq(0, 100, 25),
                               expand = expansion(mult = c(0, 0))) +
            scale_y_continuous(expand = expansion(mult = c(0, 0.08))) +
            facet_wrap(~ corr_method, nrow = 1,
                       labeller = as_labeller(function(x) vapply(as.character(x), corr_display, character(1)))) +
            labs(
                title = sprintf("%s vs Baseline Methods", method_display),
                subtitle = sprintf("%s input \u00b7 %s reference \u00b7 %d samples",
                                   modality, other_modality, n_distinct(distribution_rows$sample)),
                x = "Genes with higher correlation than baseline (%)",
                y = "Density"
            ) +
            theme_bw(base_size = 9) +
            theme(
                strip.text = element_text(size = 10, face = "bold"),
                strip.background = element_blank(),
                panel.border = element_blank(),
                axis.line = element_line(colour = "grey30", linewidth = 0.3),
                panel.grid.major.y = element_line(colour = "grey90", linewidth = 0.3),
                panel.grid.major.x = element_blank(),
                panel.grid.minor = element_blank(),
                panel.spacing.x = unit(12, "pt"),
                plot.title = element_text(face = "bold"),
                plot.subtitle = element_text(size = 7.5, colour = "grey30"),
                legend.position = "bottom",
                legend.margin = margin(0, 0, 0, 0),
                legend.box.spacing = unit(2, "pt"),
                plot.margin = margin(4, 6, 4, 4)
            )

        distribution_stem <- sprintf("%s_%s_%s_sample_improvement_distribution", folder_name, method, modality)
        distribution_png <- file.path(out_dir, paste0(distribution_stem, ".png"))
        distribution_csv <- file.path(out_dir, paste0(distribution_stem, ".csv"))
        ggsave(distribution_png, distribution, width = 5.7, height = 3.45,
               dpi = 200, limitsize = FALSE)
        write.csv(distribution_rows, distribution_csv, row.names = FALSE)
        cat(sprintf("\n[SAVE] %s\n[SAVE] %s\n", distribution_png, distribution_csv))
    }
}

# ------------------------------------------------------------------ report
if (length(notes) > 0) {
    cat("\n=== Notes (panels skipped or worth checking) ===\n")
    cat(paste0("  ", notes, collapse = "\n"), "\n")
} else {
    cat("\nAll requested panels were produced.\n")
}