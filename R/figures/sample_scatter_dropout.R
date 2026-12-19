# One sample, one method, one fixed transformation + normalization: gene-wise r_input vs
# r_recon at every dropout level, five hex scatters in one row (k = 0.3, 0.5, 0.7, 0.9, 1).
# Fixing trans and norm keeps the dropout level as the only thing that changes across panels.
#
# Usage:
#   Rscript sample_scatter_dropout.R <base_dir> <folder_name> <sample_name> <method>
#       <metric: pearson|spearman> <trans> <norm> <out_png> [sparsity_csv]
#   sparsity_csv: optional sample-level table from plot_dropout_sparsity_performance.R
#       (columns folder_name, sample_name, keep_fraction, sparsity); used only to label
#       the panels with the measured input sparsity. Skipped if missing.
# Dropout lives on the ATAC side: <base_dir>/<folder>/<sample>_INPUT_ATAC/dropout_0pN/ for
# k < 1 and the sample root for k = 1.

suppressPackageStartupMessages({
    library(readr)
    library(dplyr)
    library(ggplot2)
    library(hexbin)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 8) {
    stop("Usage: Rscript sample_scatter_dropout.R <base_dir> <folder_name> <sample_name> <method> ",
         "<metric> <trans> <norm> <out_png> [sparsity_csv]")
}
base_dir <- args[1]
folder_name <- args[2]
sample_name <- args[3]
method <- args[4]
metric <- tolower(args[5])
trans <- args[6]
norm <- args[7]
png_file <- args[8]
sparsity_csv <- if (length(args) >= 9) args[9] else ""

KEEPS <- c(0.3, 0.5, 0.7, 0.9, 1)
prefix <- switch(metric, pearson = "d_pearson", spearman = "g_spearman",
                 stop("metric must be pearson or spearman"))
metric_display <- switch(metric, pearson = "Pearson", spearman = "Spearman")
method_display <- switch(method, VAE = "VAE", DCA_mse = "DCA-MSE",
                         Transformer_denoise = "Transformer", method)

csv_of <- function(k) {
    root <- file.path(base_dir, folder_name, paste0(sample_name, "_INPUT_ATAC"))
    cond <- if (k == 1) root else file.path(root, sprintf("dropout_0p%d", round(k * 10)))
    file.path(cond, method, paste0("given_", sample_name, "_RNA_no_norm_no_trans"),
              "Figures_col_v1_raw__v2_raw__recon_revtrans_revnorm",
              paste0(prefix, "_v1_recon_reverse_trans_norm_col_scatter_v1_trans_", trans,
                     "_norm_", norm, "_v2_trans_no_trans_norm_no_norm.csv"))
}

df <- bind_rows(lapply(KEEPS, function(k) {
    f <- csv_of(k)
    if (!file.exists(f)) {
        cat(sprintf("[skip] k=%s: file not found\n  %s\n", k, f))
        return(NULL)
    }
    read_csv(f, show_col_types = FALSE) %>%
        transmute(gene = Value, x = as.numeric(ORIG), y = as.numeric(VAE)) %>%
        filter(is.finite(x), is.finite(y)) %>%
        mutate(keep_fraction = k)
}))
if (nrow(df) == 0) stop("No scatter CSV found for any keep fraction.")

sparsity <- setNames(rep(NA_real_, length(KEEPS)), KEEPS)
if (nzchar(sparsity_csv) && file.exists(sparsity_csv)) {
    sp <- read_csv(sparsity_csv, show_col_types = FALSE) %>%
        filter(folder_name == !!folder_name, sample_name == !!sample_name) %>%
        distinct(keep_fraction, sparsity)
    sparsity[as.character(sp$keep_fraction)] <- sp$sparsity
}

panel_label <- function(k) {
    s <- sparsity[as.character(k)]
    paste0(if (k == 1) "k = 1 (no dropout)" else paste0("k = ", k),
           if (is.finite(s)) sprintf("\nsparsity %.1f%%", 100 * s) else "")
}
stats <- df %>% group_by(keep_fraction) %>%
    summarise(n = n(), r_recon = mean(y), r_input = mean(x), delta = mean(y - x),
              above = 100 * mean(y > x), .groups = "drop") %>%
    mutate(label = sprintf("Mean r_recon %.3f\nMean r_input %.3f\nAbove y=x %.1f%%",
                           r_recon, r_input, above))
lv <- vapply(KEEPS[KEEPS %in% df$keep_fraction], panel_label, "")
df <- df %>% mutate(panel = factor(vapply(keep_fraction, panel_label, ""), levels = lv))
stats <- stats %>% mutate(panel = factor(vapply(keep_fraction, panel_label, ""), levels = lv))

p <- ggplot(df, aes(x = x, y = y)) +
    geom_hex(bins = 50) +
    geom_abline(slope = 1, intercept = 0, colour = "grey35", linewidth = 0.4, linetype = "dashed") +
    geom_text(data = stats, aes(x = -0.07, y = 0.97, label = label), inherit.aes = FALSE,
              hjust = 0, vjust = 1, size = 2.3, lineheight = 0.95, colour = "grey15") +
    facet_wrap(~panel, nrow = 1) +
    scale_x_continuous(limits = c(-0.1, 1), breaks = c(0, 0.5, 1)) +
    scale_y_continuous(limits = c(-0.1, 1), breaks = c(0, 0.5, 1)) +
    scale_fill_gradientn(colours = c("#5271AE", "#70ACDE", "#F5CC7D", "#FFA660", "#D85B59"),
                         name = "Gene\ncount") +
    coord_fixed(ratio = 1, expand = FALSE) +
    labs(title = sprintf("Gene-wise %s correlation across dropout levels: %s (ATAC, %s)",
                         metric_display, sample_name, method_display),
         subtitle = sprintf("Fixed preprocessing: library-size normalization to %s followed by %s | evaluated on inverse-transformed counts",
                            norm, trans),
         x = expression(r[input]), y = expression(r[recon])) +
    theme_classic(base_size = 9) +
    theme(plot.title = element_text(size = 10.5, face = "bold"),
          plot.subtitle = element_text(size = 8, colour = "grey30"),
          strip.background = element_blank(),
          strip.text = element_text(face = "bold", size = 8.5, lineheight = 0.95),
          axis.text = element_text(size = 7.5, colour = "grey20"),
          panel.spacing.x = unit(0.8, "lines"),
          legend.title = element_text(size = 8),
          legend.text = element_text(size = 7),
          legend.key.height = unit(0.9, "cm"),
          legend.key.width = unit(0.3, "cm"),
          plot.margin = margin(6, 6, 4, 6))

dir.create(dirname(png_file), recursive = TRUE, showWarnings = FALSE)
ggsave(png_file, p, width = 11, height = 3.1, units = "in", dpi = 600, bg = "white")
write.csv(stats %>% select(keep_fraction, n_genes = n, mean_r_recon = r_recon,
                           mean_r_input = r_input, mean_delta_r = delta, pct_above = above),
          sub("\\.png$", ".csv", png_file), row.names = FALSE)
cat("Saved:\n", png_file, "\n")
