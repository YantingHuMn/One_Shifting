# Dropout sparsity vs absolute reconstruction performance, across samples
#
# Post: For ATAC gene activity only, relates the sparsity actually measured on the
#   preprocessed input matrix to the absolute reconstruction performance of one method,
#   across five multinomial-downsampling keep fractions. One figure per correlation
#   metric: six transformation curves, each with at most five summary points.
#
#   Nothing here trains, reconstructs or preprocesses anything. It reads the summary CSVs
#   and the count matrices that the pipeline has already written, tolerates conditions
#   that have not finished, and can be re-run as more of them complete.
#
# Keep fractions and where each one lives, under
#   <base_dir>/<folder_name>/<sample_name>_INPUT_ATAC/ :
#   k = 0.3  dropout_0p3/      k = 0.5  dropout_0p5/
#   k = 0.7  dropout_0p7/      k = 0.9  dropout_0p9/
#   k = 1    the sample root itself -- no dropout_1 directory is expected or required.
#   The 0pN spelling is the driver's own tag (config_run_multi_ATAC_*.sh turns 0.3 into
#   0p3 before appending it to READ_DIR).
#
# Parameter:
#   base_dir     : One_Shifting_Results root, e.g. /dcs11/hongkai/data/yhu1/One_Shifting_Results
#   sample_tsv   : TSV with columns folder_name and sample_name, matched by NAME
#   method       : VAE, DCA_mse or Transformer_denoise -- only this method is required to
#                  be present; other methods in the same summary file are ignored
#   out_dir      : output directory
#   metrics      : comma separated, default "pearson,spearman"
#   summary_name : summary CSV file name, default
#                  bubble_plot_summary_col_gene_v1_raw__v2_raw__recon_revtrans_revnorm.csv
#                  It sits beside the method directories, not inside them.
# Output: see the closing report; PNG per metric, a sample-level long table, a
#   summary table, and an issues report.

suppressPackageStartupMessages({
    library(dplyr)
    library(ggplot2)
    library(arrow)
})
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
r_dir <- if (length(script_arg)) {
    normalizePath(file.path(dirname(sub("^--file=", "", script_arg[1])), ".."))
} else "../One_Shifting/R"
source(file.path(r_dir, "trans_labels.R"))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
    stop("Usage: Rscript plot_dropout_sparsity_performance.R <base_dir> <sample_tsv> ",
         "<method> <out_dir> [metrics] [summary_name] [task]")
}
base_dir <- args[1]
sample_tsv <- args[2]
method <- args[3]
out_dir <- args[4]
metrics <- if (length(args) >= 5 && nzchar(args[5])) {
    trimws(strsplit(args[5], ",")[[1]])
} else {
    c("pearson", "spearman")
}
summary_name <- if (length(args) >= 6 && nzchar(args[6])) args[6] else
    "bubble_plot_summary_col_gene_v1_raw__v2_raw__recon_revtrans_revnorm.csv"

# task (7th argument): which figures to draw, comma separated or c(A, B); default
#   dropout_keep_performance. Performance types follow from the task:
#   dropout_keep_performance, dropout_sparsity_performance -> both absolute (mean
#     reconstruction-reference correlation) and relative (reconstruction - input)
#   dropout_keep_compensation, dropout_keep_shift_advantage -> compensation: input vs
#     reconstruction per sample, and the one-shifting advantage (see the compensation block)
TASKS <- c("dropout_keep_performance", "dropout_keep_compensation",
           "dropout_keep_shift_advantage", "dropout_sparsity_performance")
tasks <- if (length(args) >= 7 && nzchar(args[7])) {
    trimws(strsplit(gsub("^c\\(|\\)$|[\"' ]", "", args[7]), ",")[[1]])
} else "dropout_keep_performance"
if (!all(tasks %in% TASKS)) stop("task must be one or more of: ", paste(TASKS, collapse = ", "))
performance_types <- c(
    if (any(tasks %in% c("dropout_keep_performance", "dropout_sparsity_performance"))) c("absolute", "relative"),
    if (any(tasks %in% c("dropout_keep_compensation", "dropout_keep_shift_advantage"))) "compensation")

metrics <- tolower(metrics)
if (!all(metrics %in% c("pearson", "spearman"))) {
    stop("metrics must be pearson and/or spearman, got: ", paste(metrics, collapse = ", "))
}

# All six are kept and plotted; none is dropped and no best-of is taken across them.
TRANS_LEVELS <- c("no_trans", "count+1", "sqrt", "sqrt+1", "log2", "log2(count+2)")
TRANS_COLOURS <- c(
    "no_trans"      = "#999999",
    "count+1"       = "#E69F00",
    "sqrt"          = "#0072B2",
    "sqrt+1"        = "#56B4E9",
    "log2"          = "#009E73",
    "log2(count+2)" = "#D55E00"
)
# One-shifting vs zero-preserving groups, used only by performance_type = compensation.
ONE_SHIFT_TRANS <- c("count+1", "sqrt+1", "log2(count+2)")
ZERO_PRES_TRANS <- c("no_trans", "sqrt", "log2")
GROUP_COLOURS <- c("One-shifting" = "#D55E00", "Zero-preserving" = "#0072B2")
# k = 1 maps to the sample root: no dropout_1 directory is looked for.
KEEPS <- c(0.3, 0.5, 0.7, 0.9, 1)
KEEP_SUBDIR <- c("0.3" = "dropout_0p3", "0.5" = "dropout_0p5",
                 "0.7" = "dropout_0p7", "0.9" = "dropout_0p9", "1" = "")
# Only the pipeline's own identifier column names are dropped by name; everything else is
# kept unless it is non-numeric. Speculative index-column names such as X1 are NOT listed,
# because a real feature column can legitimately carry that name and dropping it would
# change the sparsity denominator without saying so.
ID_COL_PATTERN <- "^(pos|gene|genes|gene_id|cell|cells|cell_id|index|rowname|rownames)$"

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
issues <- character(0)
note <- function(fmt, ...) {
    msg <- sprintf(fmt, ...)
    issues <<- c(issues, msg)
    cat("  [note] ", msg, "\n", sep = "")
}

# ------------------------------------------------------------------ sample table
if (!file.exists(sample_tsv)) stop("Sample table not found: ", sample_tsv)
st <- read.delim(sample_tsv, stringsAsFactors = FALSE, check.names = FALSE)
if (!all(c("folder_name", "sample_name") %in% names(st))) {
    stop("Sample table must have columns folder_name and sample_name (has: ",
         paste(names(st), collapse = ", "), ")")
}
st <- st[nzchar(trimws(st$folder_name)) & nzchar(trimws(st$sample_name)), , drop = FALSE]
st$folder_name <- trimws(st$folder_name)
st$sample_name <- trimws(st$sample_name)
if (nrow(st) == 0) stop("No usable rows in ", sample_tsv)
cat(sprintf("Samples: %d from %s\n", nrow(st), basename(sample_tsv)))

cond_dir_of <- function(folder_name, sample_name, keep) {
    root <- file.path(base_dir, folder_name, paste0(sample_name, "_INPUT_ATAC"))
    sub <- KEEP_SUBDIR[[as.character(keep)]]
    if (nzchar(sub)) file.path(root, sub) else root
}

# sparsity
# Read the untransformed, unnormalized ATAC input once per (sample, keep); the resulting
# sparsity is shared by all six transformations and both metrics. Any NA / NaN / Inf in
# the numeric block makes the sparsity for that condition unusable: it is recorded and
# dropped rather than counted as zero or quietly removed from the denominator.
measure_sparsity <- function(cond_dir, sample_name, tag) {
    f <- file.path(cond_dir, paste0(sample_name, "_ATAC"), "Count_Matrix_norm_by_no_norm.feather")
    if (!file.exists(f)) {
        note("%s: ATAC count matrix missing (%s)", tag, f)
        return(list(sparsity = NA_real_, path = f, n_cells = NA_real_))
    }
    df <- tryCatch(read_feather(f), error = function(e) {
        note("%s: could not read %s (%s)", tag, basename(f), conditionMessage(e)); NULL })
    if (is.null(df)) return(list(sparsity = NA_real_, path = f, n_cells = NA_real_))

    drop_named <- grepl(ID_COL_PATTERN, tolower(names(df)))
    num_ok <- vapply(df, is.numeric, logical(1))
    keep_cols <- num_ok & !drop_named
    if (!any(keep_cols)) {
        note("%s: no numeric count columns in %s", tag, basename(f))
        return(list(sparsity = NA_real_, path = f, n_cells = NA_real_))
    }
    dropped <- names(df)[!keep_cols]
    if (length(dropped) > 0) {
        cat(sprintf("      %d count column(s) kept, %d excluded: %s\n",
                    sum(keep_cols), length(dropped),
                    paste(utils::head(dropped, 5), collapse = ", ")))
    }

    m <- as.matrix(df[, keep_cols, drop = FALSE])
    n_bad <- sum(!is.finite(m))
    if (n_bad > 0) {
        note("%s: %d non-finite value(s) (NA / NaN / Inf) in the count block of %s; sparsity skipped for this condition",
             tag, n_bad, basename(f))
        return(list(sparsity = NA_real_, path = f, n_cells = length(m)))
    }
    list(sparsity = sum(m == 0) / length(m), path = f, n_cells = length(m))
}

# gather
long_rows <- list()
sp_cache  <- list()

for (i in seq_len(nrow(st))) {
    fn <- st$folder_name[i]; sn <- st$sample_name[i]
    data_type_want <- paste0(sn, "_ATAC")           # must match in full
    cat(sprintf("\n%s / %s\n", fn, sn))

    for (k in KEEPS) {
        cond <- cond_dir_of(fn, sn, k)
        tag <- sprintf("%s/%s k=%s", fn, sn, k)
        if (!dir.exists(cond)) {
            note("%s: condition directory missing (%s)", tag, cond)
            next
        }

        sp <- measure_sparsity(cond, sn, tag)
        sp_cache[[tag]] <- sp
        cat(sprintf("    k=%-3s sparsity=%s\n", k,
                    if (is.na(sp$sparsity)) "unavailable" else sprintf("%.4f", sp$sparsity)))

        scsv <- file.path(cond, summary_name)
        if (!file.exists(scsv)) {
            note("%s: summary file missing (%s)", tag, scsv)
            next
        }
        bb <- tryCatch(read.csv(scsv, stringsAsFactors = FALSE, check.names = FALSE),
                       error = function(e) {
                           note("%s: could not read %s (%s)", tag, summary_name, conditionMessage(e)); NULL })
        if (is.null(bb)) next
        needed <- c("method", "data_type", "metric", "trans", "norm",
                    "mean_performance", "mean_residual")
        if (!all(needed %in% names(bb))) {
            note("%s: %s lacks %s (has: %s)", tag, summary_name,
                 paste(setdiff(needed, names(bb)), collapse = " / "),
                 paste(names(bb), collapse = ", "))
            next
        }

        sel <- bb[trimws(bb$method) == method &
                  trimws(bb$data_type) == data_type_want &
                  tolower(trimws(bb$metric)) %in% metrics, , drop = FALSE]
        if (nrow(sel) == 0) {
            note("%s: no rows for method == %s and data_type == %s in %s",
                 tag, method, data_type_want, summary_name)
            next
        }
        sel$trans  <- trimws(sel$trans)
        sel$metric <- tolower(trimws(sel$metric))

        off <- setdiff(sel$trans, TRANS_LEVELS)
        if (length(off) > 0) {
            note("%s: ignoring unrecognised transformation(s): %s", tag,
                 paste(unique(off), collapse = ", "))
            sel <- sel[sel$trans %in% TRANS_LEVELS, , drop = FALSE]
        }

        # The summary file is written with append = TRUE and no de-duplication, so the
        # same key can appear more than once. Report and drop every copy: averaging or
        # taking a maximum would silently invent a number the pipeline never produced.
        key <- paste(sel$metric, sel$trans, sep = "|")
        dup_keys <- unique(key[duplicated(key)])
        if (length(dup_keys) > 0) {
            for (dk in dup_keys) {
                vals <- sel$mean_performance[key == dk]
                note("%s: %d duplicate rows for metric|trans = %s (mean_performance %s); all skipped",
                     tag, length(vals), dk, paste(sprintf("%.6g", vals), collapse = ", "))
            }
            sel <- sel[!(key %in% dup_keys), , drop = FALSE]
        }
        if (nrow(sel) == 0) next

        long_rows[[length(long_rows) + 1]] <- data.frame(
            folder_name = fn, sample_name = sn, keep_fraction = k,
            sparsity = sp$sparsity, method = method,
            metric = sel$metric, trans = sel$trans, norm = as.character(sel$norm),
            mean_performance = as.numeric(sel$mean_performance),
            mean_residual = as.numeric(sel$mean_residual),
            summary_path = scsv, matrix_path = sp$path,
            stringsAsFactors = FALSE)
    }
}

long_path <- file.path(out_dir, sprintf("dropout_sparsity_performance_%s_sample_level.csv", method))
summ_path <- file.path(out_dir, sprintf("dropout_sparsity_performance_%s_summary.csv", method))
iss_path  <- file.path(out_dir, sprintf("dropout_sparsity_performance_%s_issues.txt", method))

write_issues <- function() {
    writeLines(c(sprintf("method: %s", method),
                 sprintf("summary file: %s", summary_name),
                 sprintf("samples in table: %d", nrow(st)),
                 "",
                 if (length(issues) == 0) "No missing, duplicate or invalid results were found."
                 else sprintf("%d item(s):", length(issues)),
                 if (length(issues) == 0) character(0) else paste0("  - ", issues)),
               iss_path)
}

# Finding nothing is itself a result worth reporting: the issues file says which
# directories, matrices, summary files or method rows were absent, so it is written
# before exiting rather than lost to an error.
if (length(long_rows) == 0) {
    write_issues()
    cat(sprintf("\nNo usable records were found under %s for method %s.\n[SAVE] %s\n",
                base_dir, method, iss_path))
    quit(save = "no", status = 0)
}
long <- bind_rows(long_rows)

for (m in metrics) {
    miss <- long %>% filter(metric == m) %>%
        group_by(folder_name, sample_name, keep_fraction) %>%
        summarise(have = n_distinct(trans), .groups = "drop") %>%
        filter(have < length(TRANS_LEVELS))
    if (nrow(miss) > 0) {
        for (r in seq_len(nrow(miss))) {
            got <- long %>% filter(metric == m, sample_name == miss$sample_name[r],
                                   keep_fraction == miss$keep_fraction[r]) %>% pull(trans)
            note("%s/%s k=%s %s: only %d of %d transformations present (missing: %s); excluded from this keep's common sample set",
                 miss$folder_name[r], miss$sample_name[r], miss$keep_fraction[r], m,
                 miss$have[r], length(TRANS_LEVELS),
                 paste(setdiff(TRANS_LEVELS, got), collapse = ", "))
        }
    }
}

# aggregate
# Per (metric, keep): the common sample set is the samples that have a valid result for
# ALL six transformations AND a valid sparsity. Samples are weighted equally -- genes are
# never pooled across samples and never used as weights.
summary_rows <- list()
counts_rows  <- list()

for (m in metrics) {
    for (k in KEEPS) {
        sub <- long %>% filter(metric == m, keep_fraction == k, !is.na(sparsity))
        common <- sub %>%
            group_by(folder_name, sample_name) %>%
            summarise(n_trans = n_distinct(trans), .groups = "drop") %>%
            filter(n_trans == length(TRANS_LEVELS))
        n_samp <- nrow(common)
        counts_rows[[length(counts_rows) + 1]] <-
            data.frame(metric = m, keep_fraction = k, n_samples = n_samp,
                       stringsAsFactors = FALSE)
        if (n_samp == 0) next

        sub <- sub %>% semi_join(common, by = c("folder_name", "sample_name"))
        # One sparsity per sample at this keep, so the x position is a plain unweighted
        # mean over samples and is identical for all six transformations.
        sp_per_sample <- sub %>%
            distinct(folder_name, sample_name, sparsity) %>% pull(sparsity)

        agg <- sub %>%
            group_by(trans) %>%
            summarise(mean_performance = mean(mean_performance),
                      sd_performance = if (n() > 1) sd(mean_performance) else NA_real_,
                      n_samples = n(), .groups = "drop") %>%
            mutate(metric = m, keep_fraction = k,
                   mean_sparsity = mean(sp_per_sample),
                   sd_sparsity = if (length(sp_per_sample) > 1) sd(sp_per_sample) else NA_real_)
        summary_rows[[length(summary_rows) + 1]] <- agg
    }
}

counts <- bind_rows(counts_rows)
if (length(summary_rows) == 0) {
    cat("\n[warn] no (metric, keep) cell had a complete common sample set; no figure drawn\n")
    summ <- data.frame()
} else {
    summ <- bind_rows(summary_rows) %>%
        mutate(trans = factor(trans, levels = TRANS_LEVELS)) %>%
        arrange(metric, trans, mean_sparsity)
}

# plot
sample_levels <- unique(paste(st$folder_name, st$sample_name, sep = " / "))
combA <- list()  # Figure A data per metric x performance type, reused by the 4 x 6 figure
for (performance_type in performance_types) {
performance_column <- if (performance_type == "absolute") "mean_performance" else "mean_residual"
plot_long <- long
if (performance_type == "relative") plot_long$mean_residual <- -plot_long$mean_residual
for (m in metrics) {
    if (performance_type == "compensation") {
        # mean_residual = r_input - r_recon (Delta r), so r_input = r_recon + Delta r and
        # improvement = -Delta r. Each group value is the equally weighted mean of its three
        # transformations; a (sample, k) is used only if all three of a group are present.
        g <- long %>% filter(metric == m, is.finite(mean_performance), is.finite(mean_residual)) %>%
            mutate(group = ifelse(trans %in% ONE_SHIFT_TRANS, "One-shifting", "Zero-preserving"),
                   r_recon = mean_performance,
                   r_input = mean_performance + mean_residual,
                   improvement = -mean_residual) %>%
            group_by(folder_name, sample_name, keep_fraction, sparsity, group) %>%
            summarise(n_trans = n_distinct(trans), r_input = mean(r_input),
                      r_recon = mean(r_recon), improvement = mean(improvement), .groups = "drop") %>%
            filter(n_trans == 3) %>% select(-n_trans) %>%
            mutate(sample_id = factor(paste(folder_name, sample_name, sep = " / "), levels = sample_levels))
        if (nrow(g) == 0) {
            cat(sprintf("\n[skip] %s: no complete transformation groups for compensation\n", m))
            next
        }
        method_display <- switch(method, VAE = "VAE", DCA_mse = "DCA-MSE",
                                 Transformer_denoise = "Transformer", method)
        metric_display <- switch(m, pearson = "Pearson", spearman = "Spearman", m)

        # Figure C1: input and reconstruction correlation with the paired reference.
        # The summary file compares raw input (v1_raw) with the raw reference, so r_input does
        # not depend on the transformation and is the same for both groups; it is drawn once.
        dC <- bind_rows(
            g %>% group_by(sample_id, keep_fraction) %>%
                summarise(value = mean(r_input), .groups = "drop") %>%
                mutate(group = "Input (before reconstruction)"),
            g %>% transmute(sample_id, keep_fraction, value = r_recon,
                            group = paste0(group, " reconstruction"))) %>%
            mutate(k_label = factor(as.character(keep_fraction), levels = as.character(KEEPS)),
                   group = factor(group, levels = c("One-shifting reconstruction",
                                                    "Zero-preserving reconstruction",
                                                    "Input (before reconstruction)")))
        pC <- ggplot(dC, aes(x = k_label, y = value, colour = group, linetype = group,
                             shape = group, group = group)) +
            geom_line(linewidth = 0.8, na.rm = TRUE) +
            geom_point(size = 2.4, na.rm = TRUE) +
            facet_wrap(~sample_id, ncol = 2, scales = "free_y",
                       labeller = labeller(sample_id = function(x) sub(" / ", "\n", x))) +
            scale_colour_manual(values = c("One-shifting reconstruction" = unname(GROUP_COLOURS["One-shifting"]),
                                           "Zero-preserving reconstruction" = unname(GROUP_COLOURS["Zero-preserving"]),
                                           "Input (before reconstruction)" = "grey45"), name = NULL) +
            scale_linetype_manual(values = c("One-shifting reconstruction" = "solid",
                                             "Zero-preserving reconstruction" = "solid",
                                             "Input (before reconstruction)" = "dashed"), name = NULL) +
            scale_shape_manual(values = c("One-shifting reconstruction" = 16,
                                          "Zero-preserving reconstruction" = 16,
                                          "Input (before reconstruction)" = 1), name = NULL) +
            scale_x_discrete(drop = FALSE) +
            labs(title = "Reconstruction compensates for signal lost to sparsity",
                 subtitle = sprintf("%s \u00b7 ATAC gene activity input \u00b7 %s", method_display, metric_display),
                 x = "Keep fraction k (smaller = sparser)",
                 y = sprintf("Mean gene-wise %s correlation with paired reference", metric_display)) +
            theme_bw(base_size = 11) +
            theme(plot.title = element_text(face = "bold"),
                  strip.text = element_text(size = 8.5),
                  plot.subtitle = element_text(size = 9, colour = "grey25"),
                  panel.grid.minor = element_blank(), legend.position = "right")
        stemC <- sprintf("dropout_keep_compensation_%s_%s", method, m)
        if ("dropout_keep_compensation" %in% tasks) {
        ggsave(file.path(out_dir, paste0(stemC, ".png")), pC, width = 10,
               height = max(5, 3.2 * ceiling(n_distinct(dC$sample_id) / 2) + 1.5),
               dpi = 300, limitsize = FALSE)
        writeLines(paste0(
            "Each panel shows one sample. All correlations are computed in the original count space. Dashed grey line: ",
            "correlation between the raw input counts and the raw paired reference, which does not depend on the ",
            "transformation; solid lines: correlation between the reconstruction, mapped back by inverting the ",
            "transformation and the library-size normalization, and the raw paired reference. Each reconstruction value is the equally ",
            "weighted mean of the three one-shifting (count+1, sqrt+1, log2(count+2)) or three zero-preserving ",
            "(no_trans, sqrt, log2) transformations. The vertical gap between solid and dashed lines is the improvement. ",
            "The paired reference is not resampled. Y axes are free per sample."),
            file.path(out_dir, paste0(stemC, "_caption.txt")))
        cat("\n[SAVE] ", file.path(out_dir, paste0(stemC, ".png")), "\n", sep = "")
        }

        # Figure C2: one-shifting advantage in improvement, per sample and averaged.
        adv <- g %>% select(folder_name, sample_name, sample_id, keep_fraction, sparsity, group, improvement) %>%
            tidyr::pivot_wider(names_from = group, values_from = improvement) %>%
            filter(is.finite(`One-shifting`), is.finite(`Zero-preserving`)) %>%
            mutate(advantage = `One-shifting` - `Zero-preserving`,
                   k_label = factor(as.character(keep_fraction), levels = as.character(KEEPS)))
        adv_mean <- adv %>% group_by(keep_fraction, k_label) %>%
            summarise(advantage = mean(advantage), n_samples = n(), .groups = "drop")
        pD <- ggplot(adv, aes(x = k_label, y = advantage)) +
            geom_hline(yintercept = 0, colour = "grey60", linewidth = 0.4) +
            geom_line(aes(colour = sample_id, group = sample_id), linewidth = 0.6, alpha = 0.8) +
            geom_point(aes(colour = sample_id), size = 2, alpha = 0.8) +
            geom_line(data = adv_mean, aes(group = 1), colour = "black", linewidth = 1.2) +
            geom_point(data = adv_mean, colour = "black", size = 3) +
            scale_colour_brewer(palette = "Set2", name = "Sample") +
            scale_x_discrete(drop = FALSE) +
            labs(title = "One-shifting advantage grows with sparsity",
                 subtitle = sprintf("%s \u00b7 ATAC gene activity input \u00b7 %s \u00b7 black = mean across samples",
                                    method_display, metric_display),
                 x = "Keep fraction k (smaller = sparser)",
                 y = "Improvement: one-shifting \u2212 zero-preserving") +
            theme_bw(base_size = 11) +
            theme(plot.title = element_text(face = "bold"),
                  plot.subtitle = element_text(size = 9, colour = "grey25"),
                  panel.grid.minor = element_blank(), legend.position = "right",
                  legend.text = element_text(size = 8))
        stemD <- sprintf("dropout_keep_shift_advantage_%s_%s", method, m)
        if ("dropout_keep_shift_advantage" %in% tasks) {
        ggsave(file.path(out_dir, paste0(stemD, ".png")), pD, width = 8.5, height = 5,
               dpi = 300, limitsize = FALSE)
        writeLines(paste0(
            "Improvement is reconstruction correlation minus input correlation, averaged over the three one-shifting ",
            "or the three zero-preserving transformations. The y axis is their difference; positive values favour ",
            "one-shifting. Colored lines: individual samples; black line: equally weighted mean across samples."),
            file.path(out_dir, paste0(stemD, "_caption.txt")))
        cat("[SAVE] ", file.path(out_dir, paste0(stemD, ".png")), "\n", sep = "")
        }

        # Table: values, the change relative to k = 1, and the within-sample trend.
        tab <- g %>% select(folder_name, sample_name, keep_fraction, sparsity, group, r_input, r_recon, improvement) %>%
            group_by(folder_name, sample_name, group) %>%
            mutate(r_input_change_vs_k1 = r_input / r_input[keep_fraction == 1][1] - 1,
                   r_recon_change_vs_k1 = r_recon / r_recon[keep_fraction == 1][1] - 1) %>%
            ungroup() %>%
            left_join(adv %>% select(folder_name, sample_name, keep_fraction, advantage),
                      by = c("folder_name", "sample_name", "keep_fraction")) %>%
            arrange(sample_name, group, keep_fraction)
        write.csv(tab, file.path(out_dir, sprintf("dropout_compensation_%s_%s_table.csv", method, m)), row.names = FALSE)
        trend_tab <- adv %>% group_by(folder_name, sample_name) %>%
            summarise(n_k = n(),
                      spearman_rho_sparsity_vs_advantage = if (n() >= 3) suppressWarnings(cor(sparsity, advantage, method = "spearman")) else NA_real_,
                      advantage_k1 = advantage[keep_fraction == 1][1],
                      advantage_k0.3 = advantage[keep_fraction == 0.3][1], .groups = "drop")
        mean_tab <- g %>% group_by(keep_fraction, group) %>%
            summarise(n_samples = n(), sparsity = mean(sparsity), r_input = mean(r_input),
                      r_recon = mean(r_recon), improvement = mean(improvement), .groups = "drop") %>%
            left_join(adv_mean %>% select(keep_fraction, advantage), by = "keep_fraction")
        write.csv(trend_tab, file.path(out_dir, sprintf("dropout_compensation_%s_%s_trend_by_sample.csv", method, m)), row.names = FALSE)
        write.csv(mean_tab, file.path(out_dir, sprintf("dropout_compensation_%s_%s_mean_across_samples.csv", method, m)), row.names = FALSE)
        cat("[SAVE] compensation tables for ", m, "\n", sep = "")
        next
    }
    # Figure A: k-aligned, one panel per sample. Needs a finite performance only; a
    # missing sparsity does not remove a point here.
    if ("dropout_keep_performance" %in% tasks) {
    dA <- plot_long %>% filter(metric == m, is.finite(.data[[performance_column]]))
    cntA <- data.frame(keep_fraction = KEEPS, n_samples = vapply(KEEPS,
        function(k) n_distinct(dA$sample_name[dA$keep_fraction == k]), integer(1)))
    lvA_trans <- TRANS_LEVELS
    lvA_sample <- sample_levels
    if (performance_type == "absolute") {
        # Input line: r_input = r_recon + Delta r (raw input vs reference; same for all six
        # transformations, so averaged once per sample x k). Last panel: equally weighted
        # mean across the samples available at each k, for all seven lines.
        dA <- bind_rows(dA, dA %>% filter(is.finite(mean_residual)) %>%
            group_by(folder_name, sample_name, keep_fraction) %>%
            summarise(mean_performance = mean(mean_performance + mean_residual), .groups = "drop") %>%
            mutate(trans = "Input"))
        lvA_trans <- c(TRANS_LEVELS, "Input")
    }
    # Last panel (absolute and relative): equally weighted mean across samples at each k.
    dA <- bind_rows(dA, dA %>% group_by(keep_fraction, trans) %>%
        summarise(!!performance_column := mean(.data[[performance_column]]), .groups = "drop") %>%
        mutate(folder_name = "Average", sample_name = "across samples"))
    lvA_sample <- c(sample_levels, "Average / across samples")
    dA <- dA %>%
        mutate(trans = factor(trans, levels = lvA_trans),
               sample_id = factor(paste(folder_name, sample_name, sep = " / "), levels = lvA_sample),
               k_label = factor(as.character(keep_fraction), levels = as.character(KEEPS)))
    sub_txt_A <- paste0("Samples used: ",
                        paste(sprintf("k=%s (n=%d)", cntA$keep_fraction, cntA$n_samples),
                              collapse = "; "))
    if (nrow(dA) == 0) {
        cat(sprintf("\n[skip] %s: nothing to plot for the keep-fraction figure. %s\n", m, sub_txt_A))
    } else {
        # Same encoding as the other paper figures: one colour per base function,
        # filled shape + solid line = one-shifting, hollow shape + dashed line = zero-preserving.
        A_COL <- c("no_trans" = "#E8945A", "count+1" = "#E8945A",
                   "sqrt" = "#7D97CC", "sqrt+1" = "#7D97CC",
                   "log2" = "#C9718F", "log2(count+2)" = "#C9718F", "Input" = "grey25")
        A_SHAPE <- c("no_trans" = 1, "count+1" = 16, "sqrt" = 0, "sqrt+1" = 15,
                     "log2" = 2, "log2(count+2)" = 17, "Input" = 4)
        A_LT <- c("no_trans" = "dashed", "count+1" = "solid", "sqrt" = "dashed", "sqrt+1" = "solid",
                  "log2" = "dashed", "log2(count+2)" = "solid", "Input" = "dotted")
        A_LAB <- function(b) {
            b <- as.character(b)
            parse(text = ifelse(b == "Input", '"Input (no reconstruction)"', as.character(trans_labels(b))))
        }
        A_STRIP <- function(x) ifelse(x == "Average / across samples", "Average across samples",
                                      sub("^(.*) / (.*)$", "\\2 (\\1)",
                                          gsub("_", " ", sub("_Multiome.*$", "", x))))
        method_display_A <- switch(method, VAE = "VAE", DCA_mse = "DCA-MSE",
                                   Transformer_denoise = "Transformer", method)
        metric_display_A <- switch(m, pearson = "Pearson", spearman = "Spearman", m)
        pA <- ggplot(dA, aes(x = k_label, y = .data[[performance_column]],
                             colour = trans, shape = trans, linetype = trans, group = trans)) +
            geom_line(linewidth = 0.8, na.rm = TRUE) +
            geom_point(size = 3, stroke = 1.1, na.rm = TRUE) +
            facet_wrap(~sample_id, ncol = 3, scales = "free_y",
                       labeller = labeller(sample_id = A_STRIP)) +
            scale_colour_manual(values = A_COL, breaks = lvA_trans, labels = A_LAB, drop = FALSE,
                                name = "Transformation") +
            scale_shape_manual(values = A_SHAPE, breaks = lvA_trans, labels = A_LAB, drop = FALSE,
                               name = "Transformation") +
            scale_linetype_manual(values = A_LT, breaks = lvA_trans, labels = A_LAB, drop = FALSE,
                                  name = "Transformation") +
            scale_x_discrete(drop = FALSE) +
            labs(
                title = if (performance_type == "absolute") "Reconstruction performance across dropout levels"
                        else "Reconstruction improvement across dropout levels",
                subtitle = sprintf("%s | ATAC gene activity | %s | n = %d samples",
                                   method_display_A, metric_display_A, max(cntA$n_samples)),
                x = "Keep fraction k (smaller = sparser)",
                y = if (performance_type == "absolute") expression("Mean " * r[recon])
                    else expression("Mean (" * r[recon] - r[input] * ")")
            ) +
            theme_bw(base_size = 13) +
            theme(
                plot.title = element_text(face = "bold", size = 17),
                plot.subtitle = element_text(size = 11.5, colour = "grey30"),
                strip.background = element_rect(fill = "grey20", colour = "black"),
                strip.text = element_text(colour = "white", face = "bold", size = 10.5),
                panel.grid.minor = element_blank(),
                legend.title = element_text(face = "bold"),
                legend.key.width = unit(1.6, "lines"),
                legend.position = "right"
            )

        stemA <- sprintf("dropout_keep_performance_%s_%s_%s", method, m, performance_type)
        ggsave(file.path(out_dir, paste0(stemA, ".png")), pA, width = 14,
               height = 1.5 + 3.6 * ceiling(n_distinct(dA$sample_id) / 3),
               dpi = 300, limitsize = FALSE)
        writeLines(paste0(
            "Each panel shows one sample; the last panel is the equally weighted mean across samples. ",
            "Lines connect results across keep fractions k for each transformation. Filled shapes and solid lines: ",
            "one-shifting transformations; hollow shapes and dashed lines: zero-preserving transformations. ",
            if (performance_type == "absolute") "Grey dotted line: correlation between the raw input and the paired reference, before reconstruction. " else "",
            "Y axes are free per panel."),
            file.path(out_dir, paste0(stemA, "_caption.txt")))
        cat("\n[SAVE] ", file.path(out_dir, paste0(stemA, ".png")), "\n", sep = "")
        combA[[length(combA) + 1]] <- list(d = dA, col = performance_column, m = m,
                                           pt = performance_type)
    }
    }
    if (!"dropout_sparsity_performance" %in% tasks) next

    # Figure B: measured sparsity, transformation-level points and one mean curve per sample.
    d <- plot_long %>% filter(metric == m, is.finite(sparsity), is.finite(.data[[performance_column]])) %>%
        mutate(mean_sparsity = sparsity, trans = factor(trans, levels = TRANS_LEVELS),
               performance = .data[[performance_column]],
               sample_id = factor(paste(folder_name, sample_name, sep = " / "),
                                  levels = unique(paste(st$folder_name, st$sample_name, sep = " / "))),
               k_label = factor(as.character(keep_fraction), levels = as.character(KEEPS)))
    trend <- d %>%
        group_by(sample_id, keep_fraction, mean_sparsity) %>%
        summarise(n_trans = n_distinct(trans), performance = mean(performance), .groups = "drop") %>%
        filter(n_trans == length(TRANS_LEVELS)) %>%
        arrange(sample_id, mean_sparsity)
    cnt <- data.frame(keep_fraction = KEEPS, n_samples = vapply(KEEPS,
        function(k) n_distinct(d$sample_id[d$keep_fraction == k]), integer(1)))
    sub_txt <- paste0("Samples used: ",
                      paste(sprintf("k=%s (n=%d)", cnt$keep_fraction, cnt$n_samples),
                            collapse = "; "))
    if (nrow(d) == 0) {
        cat(sprintf("\n[skip] %s: nothing to plot. %s\n", m, sub_txt))
        next
    }

    method_display <- switch(method, VAE = "VAE", DCA_mse = "DCA-MSE",
                             Transformer_denoise = "Transformer", method)
    metric_display <- switch(m, pearson = "Pearson correlation", spearman = "Spearman correlation", m)
    caption_text <- paste0(
        "Each point represents one sample, keep fraction k and transformation. Each gray curve connects the equally weighted means across all six transformations for one sample.\n",
        "Points require finite performance and input sparsity; a curve mean additionally requires all six transformations. Normalization is not a grouping or visual encoding variable; the existing per-transformation results are used.\n",
        "Colors identify keep fraction k; shapes identify transformations (hollow = no shifting, filled = one shifting). Gray lines connect means within a sample in increasing measured sparsity; samples have no separate visual encoding and missing conditions are not imputed.\n",
        "Sparsity is measured on the untransformed, unnormalized ATAC input; retained genes and cells can differ by k.\n",
        if (performance_type == "absolute") "Performance is the mean gene-wise reconstruction correlation.\n" else "Improvement is reconstruction correlation minus input correlation; higher values indicate greater improvement.\n",
        sub_txt)

    p <- ggplot(d, aes(x = mean_sparsity, y = performance,
                       colour = k_label, shape = trans)) +
        geom_line(data = trend, aes(x = mean_sparsity, y = performance, group = sample_id),
                  inherit.aes = FALSE, colour = "grey60", linewidth = 0.7,
                  alpha = 0.85, na.rm = TRUE, show.legend = FALSE) +
        geom_point(size = 2.8, stroke = 1, alpha = 0.85, na.rm = TRUE) +
        scale_shape_manual(values = c("no_trans" = 1, "count+1" = 16, "sqrt" = 0,
                                      "sqrt+1" = 15, "log2" = 2, "log2(count+2)" = 17),
                           breaks = TRANS_LEVELS, drop = FALSE, name = "Transformation") +
        scale_colour_manual(values = setNames(c("#FFA660", "#D3B0DE", "#A7B8DB", "#ACD1BE", "#DBA3B4"),
                                             as.character(KEEPS)),
                            breaks = as.character(KEEPS), labels = paste0("k = ", KEEPS),
                            drop = FALSE, name = "Keep fraction") +
        scale_x_continuous(labels = function(v) sprintf("%.0f%%", 100 * v)) +
        scale_y_continuous(expand = expansion(mult = c(0.05, 0.08))) +
        labs(
            title = if (performance_type == "absolute") "Reconstruction performance across input sparsity" else "Reconstruction improvement across input sparsity",
            subtitle = sprintf("%s \u00b7 ATAC gene activity input \u00b7 %s", method_display, metric_display),
            x = "Input sparsity (%)",
            y = if (performance_type == "absolute") "Mean gene-wise reconstruction correlation" else "Mean correlation improvement (reconstruction - input)"
        ) +
        theme_bw(base_size = 11) +
        theme(
            plot.title = element_text(face = "bold"),
            plot.subtitle = element_text(size = 9, colour = "grey25"),
            plot.caption = element_text(size = 6.6, colour = "grey35", hjust = 0),
            panel.grid.minor = element_blank(),
            legend.position = "right"
        )

    stem <- sprintf("dropout_sparsity_performance_%s_%s_%s", method, m, performance_type)
    ggsave(file.path(out_dir, paste0(stem, ".png")), p, width = 10,
           height = 7,
           dpi = 300, limitsize = FALSE)
    writeLines(caption_text, file.path(out_dir, paste0(stem, "_caption.txt")))
    cat("\n[SAVE] ", file.path(out_dir, paste0(stem, ".png")), "\n", sep = "")
}
}

# Figure A combined: one row per metric x performance type (same data, scales and
# encodings as the 2 x 3 figures above), columns = samples + mean. Also one file per row.
if ("dropout_keep_performance" %in% tasks && length(combA) > 0) {
    lv_all <- c(TRANS_LEVELS, "Input")
    combA <- combA[order(match(vapply(combA, `[[`, "", "m"), metrics),
                         match(vapply(combA, `[[`, "", "pt"), c("absolute", "relative")))]
    # Short column labels: sample name without the "_Multiome..." suffix, "_" -> " ".
    C_STRIP <- function(x) ifelse(x == "Average / across samples", "Mean",
                                  gsub("_", " ", sub("_Multiome.*$", "", sub("^.* / ", "", x))))
    row_plot <- function(e, top = TRUE, bottom = TRUE) {
        ylab <- if (e$pt == "absolute") '"Mean correlation"' else '"Mean (" * r[recon] - r[input] * ")"'
        d <- e$d %>% mutate(trans = factor(as.character(trans), levels = lv_all))
        ggplot(d, aes(x = k_label, y = .data[[e$col]],
                      colour = trans, shape = trans, linetype = trans, group = trans)) +
            geom_line(linewidth = 0.2, na.rm = TRUE) +
            geom_point(size = 0.6, stroke = 0.25, na.rm = TRUE) +
            facet_wrap(~sample_id, nrow = 1, scales = "free_y",
                       labeller = labeller(sample_id = C_STRIP)) +
            scale_colour_manual(values = A_COL, limits = lv_all, labels = A_LAB, name = NULL) +
            scale_shape_manual(values = A_SHAPE, limits = lv_all, labels = A_LAB, name = NULL) +
            scale_linetype_manual(values = A_LT, limits = lv_all, labels = A_LAB, name = NULL) +
            scale_x_discrete(drop = FALSE) +
            scale_y_continuous(breaks = scales::breaks_pretty(n = 3)) +
            guides(colour = guide_legend(nrow = 1)) +
            labs(x = if (bottom) "Keep fraction k (smaller = sparser)" else NULL,
                 y = parse(text = ylab)) +
            theme_bw(base_size = 7) +
            theme(strip.background = element_blank(),
                  strip.text = if (top) element_text(face = "bold", size = 7) else element_blank(),
                  axis.text = element_text(size = 6, colour = "grey20"),
                  axis.text.x = if (bottom) element_text(size = 6, colour = "grey20") else element_blank(),
                  axis.title.y = element_text(size = 7),
                  panel.grid.minor = element_blank(),
                  panel.grid.major = element_line(colour = "grey92", linewidth = 0.3),
                  panel.border = element_rect(colour = "grey55", linewidth = 0.4),
                  axis.ticks = element_line(colour = "grey55", linewidth = 0.3),
                  panel.spacing.y = unit(0.3, "lines"),
                  panel.spacing.x = unit(0.35, "lines"),
                  legend.position = "bottom",
                  legend.text = element_text(size = 7),
                  legend.key.width = unit(1.4, "lines"),
                  legend.key.spacing.x = unit(6, "pt"),
                  plot.margin = margin(1.5, 2, 1.5, 2))
    }
    # Row label (e.g. "Pearson / Absolute") as its own left column, spanning the panel rows.
    add_row_label <- function(e, g) {
        lab <- sprintf("%s\n%s", switch(e$m, pearson = "Pearson", spearman = "Spearman", e$m),
                       tools::toTitleCase(e$pt))
        pr <- g$layout[grepl("^panel", g$layout$name), ]
        g <- gtable::gtable_add_cols(g, unit(0.34, "in"), 0)
        gtable::gtable_add_grob(g, grid::textGrob(lab, rot = 90, gp = grid::gpar(fontface = "bold", fontsize = 7.5,
                                                                                lineheight = 0.95)),
                                t = min(pr$t), b = max(pr$b), l = 1, clip = "off", name = "row-label")
    }
    save_both <- function(p, stem, w, h) {
        ggsave(file.path(out_dir, paste0(stem, ".png")), p, width = w, height = h, dpi = 600, bg = "white")
        cat(sprintf("\n[SAVE] %s", file.path(out_dir, paste0(stem, ".png"))), "\n")
    }
    n <- length(combA)
    # Stack the rows with gtable (installed patchwork is incompatible with ggplot2 4):
    # rbind(size = "max") aligns the panel columns; one shared legend is added at the bottom.
    rows <- lapply(seq_len(n), function(i) add_row_label(combA[[i]],
        ggplotGrob(row_plot(combA[[i]], top = i == 1, bottom = i == n) + theme(legend.position = "none"))))
    leg_src <- ggplotGrob(row_plot(combA[[c(which(vapply(combA, `[[`, "", "pt") == "absolute"), 1)[1]]]))
    li <- which(leg_src$layout$name == "guide-box-bottom")
    leg <- leg_src$grobs[[li]]
    pC <- do.call(rbind, c(rows, size = "max"))
    pC <- gtable::gtable_add_rows(pC, unit(0.08, "in"))
    pC <- gtable::gtable_add_rows(pC, leg_src$heights[leg_src$layout$t[li]] + unit(0.1, "in"))
    pC <- gtable::gtable_add_grob(pC, leg, t = nrow(pC), l = 1, r = ncol(pC))
    stemAC <- sprintf("dropout_keep_performance_%s_combined", method)
    save_both(pC, stemAC, 8.5, 0.85 + 0.95 * n)
    for (e in combA) save_both(add_row_label(e, ggplotGrob(row_plot(e))), sprintf("dropout_keep_performance_%s_%s_%s_row", method, e$m, e$pt), 8.5, 1.65)
    ids <- levels(combA[[1]]$d$sample_id)
    write.table(data.frame(column = seq_along(ids), label = C_STRIP(ids),
                           full_name = ifelse(ids == "Average / across samples",
                                              "Equally weighted mean across the samples available at each k", ids)),
                file.path(out_dir, paste0(stemAC, "_column_labels.tsv")), sep = "\t", quote = FALSE, row.names = FALSE)
    writeLines(paste0(
        "Rows: metric | performance type (Absolute = mean r_recon; Relative = mean (r_recon - r_input)). ",
        "Columns: samples (see _column_labels.tsv) and the equally weighted mean across samples. ",
        "Each panel has its own y axis, as in the 2 x 3 figures. Filled shapes and solid lines: one-shifting; ",
        "hollow shapes and dashed lines: zero-preserving; grey dotted line with crosses (absolute rows only): ",
        "raw input vs reference before reconstruction."),
        file.path(out_dir, paste0(stemAC, "_caption.txt")))

    # Mean-only summary: the "Mean" column of the combined figure as a 2 x 2 grid
    # (rows = metric, columns = performance type), with the across-sample SD as error bars.
    sdA <- bind_rows(lapply(combA, function(e) e$d %>%
        filter(sample_id != "Average / across samples", is.finite(.data[[e$col]])) %>%
        group_by(keep_fraction, k_label, trans) %>%
        summarise(mean = mean(.data[[e$col]]), sd = sd(.data[[e$col]]), n_samples = n(),
                  .groups = "drop") %>%
        mutate(metric = e$m, performance_type = e$pt)))
    sdA <- sdA %>% mutate(
        trans = factor(as.character(trans), levels = lv_all),
        metric_lab = factor(unname(c(pearson = "Pearson", spearman = "Spearman")[metric]),
                            levels = c("Pearson", "Spearman")),
        pt_lab = factor(ifelse(performance_type == "absolute", '"Absolute: mean " * r[recon]',
                               '"Relative: mean (" * r[recon] - r[input] * ")"'),
                        levels = c('"Absolute: mean " * r[recon]',
                                   '"Relative: mean (" * r[recon] - r[input] * ")"')))
    # facet_wrap (not facet_grid) so each of the four panels gets its own y axis
    sdA <- sdA %>% arrange(metric_lab, pt_lab) %>%
        mutate(panel = paste0('bold("', metric_lab, '")', ' * "  |  " * ', pt_lab),
               panel = factor(panel, levels = unique(panel)))
    dodge <- position_dodge(width = 0.55)
    pM <- ggplot(sdA, aes(x = k_label, y = mean, colour = trans, shape = trans,
                          linetype = trans, group = trans)) +
        geom_errorbar(aes(ymin = mean - sd, ymax = mean + sd), width = 0.25, linewidth = 0.25,
                      linetype = "solid", position = dodge, na.rm = TRUE, show.legend = FALSE) +
        geom_line(linewidth = 0.3, position = dodge, na.rm = TRUE) +
        geom_point(size = 0.9, stroke = 0.35, position = dodge, na.rm = TRUE) +
        facet_wrap(~panel, ncol = 2, scales = "free_y", labeller = label_parsed) +
        scale_colour_manual(values = A_COL, limits = lv_all, labels = A_LAB, name = NULL) +
        scale_shape_manual(values = A_SHAPE, limits = lv_all, labels = A_LAB, name = NULL) +
        scale_linetype_manual(values = A_LT, limits = lv_all, labels = A_LAB, name = NULL) +
        scale_x_discrete(drop = FALSE) +
        scale_y_continuous(breaks = scales::breaks_pretty(n = 4)) +
        guides(colour = guide_legend(nrow = 2, byrow = TRUE)) +
        labs(x = "Keep fraction k (smaller = sparser)",
             y = sprintf("Mean across samples ± SD (n = %d)", max(sdA$n_samples))) +
        theme_bw(base_size = 8) +
        theme(strip.background = element_blank(),
              strip.text = element_text(face = "bold", size = 8),
              axis.text = element_text(size = 7, colour = "grey20"),
              panel.grid.minor = element_blank(),
              panel.grid.major = element_line(colour = "grey92", linewidth = 0.3),
              panel.border = element_rect(colour = "grey55", linewidth = 0.4),
              axis.ticks = element_line(colour = "grey55", linewidth = 0.3),
              panel.spacing = unit(0.6, "lines"),
              legend.position = "bottom",
              legend.text = element_text(size = 7.5),
              legend.key.width = unit(1.6, "lines"),
              legend.key.spacing.x = unit(6, "pt"),
              plot.margin = margin(3, 4, 3, 3))
    stemAM <- sprintf("dropout_keep_performance_%s_mean_sd", method)
    save_both(pM, stemAM, 6.2, 1.4 + 2.1 * ceiling(nlevels(sdA$panel) / 2))
    write.csv(sdA %>% select(metric, performance_type, keep_fraction, trans, mean, sd, n_samples) %>%
                  arrange(metric, performance_type, trans, keep_fraction),
              file.path(out_dir, paste0(stemAM, ".csv")), row.names = FALSE)
    writeLines(paste0(
        "Rows: metric; columns: performance type (Absolute = mean r_recon; Relative = mean (r_recon - r_input)). ",
        "Points: equally weighted mean across samples at each keep fraction k (same values as the Mean column of ",
        "the combined figure); error bars: ± 1 SD across samples. Points are dodged horizontally to avoid overlap. ",
        "Filled shapes and solid lines: one-shifting; hollow shapes and dashed lines: zero-preserving; grey dotted ",
        "line with crosses (absolute column only): raw input vs reference before reconstruction."),
        file.path(out_dir, paste0(stemAM, "_caption.txt")))
}

# tables
write.csv(long %>% arrange(metric, trans, keep_fraction, folder_name, sample_name),
          long_path, row.names = FALSE)
if (nrow(summ) > 0) {
    write.csv(summ %>% select(metric, keep_fraction, trans, mean_sparsity, sd_sparsity,
                              mean_performance, sd_performance, n_samples),
              summ_path, row.names = FALSE)
}
write_issues()

cat(sprintf("[SAVE] %s\n[SAVE] %s\n[SAVE] %s\n",
            long_path, if (nrow(summ) > 0) summ_path else "(no summary rows)", iss_path))
cat(sprintf("\nIssues recorded: %d (see %s)\n", length(issues), basename(iss_path)))