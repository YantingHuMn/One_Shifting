# Across-sample average bubble plot for the six raw-target prediction tasks (MLP, Transformer).
# Usage: Rscript average_prediction_bubble_plot.R <base_dir> <out_dir> [sample_tsv]
#
# Reads, per sample, the compare_combinations_trans_norm.csv of the same six tasks as
# combine_prediction_tasks.R (nothing is retrained or recomputed):
#   task 0 within RNA, 1 within ATAC        (space raw_counts)
#   task 2 cross ATAC->RNA same genes, 3 cross RNA->ATAC TF->HVG,
#   task 4 cross ATAC->RNA TF->HVG,    5 cross RNA->ATAC same genes   (space original_scale)
# Two figures, one per way of averaging the gene-wise correlations:
#   defined           : undefined correlations EXCLUDED  (mean_*_defined)
#   undefined_as_zero : undefined correlations counted as 0 (mean_*_all_undefined_as_zero)
#
# Per sample (same rule as the per-sample bubble, select_best_norm_MLP.R): best norm per
# transformation by Pearson + Spearman combined rank; then rank the 6 transformations within
# model x task x metric (1 = best). Across samples (as average_rna_atac_bubble_plot.R): mean
# performance and mean rank per model x task x metric x transformation.
# Plot: one figure per model (MLP, Transformer separately; only the samples are averaged);
# x = task, facet = Pearson / Spearman, y = transformation ordered by the left bar
# (average rank over that model's 12 columns, best on top), size = rank of the average rank within the
# column, fill = average mean performance (one colour scale per figure).
# Outputs (PNG only) in out_dir:
#   prediction_bubble_across_samples_<model>_<mean_type>.png
#   prediction_bubble_across_samples_<mean_type>_raw_table_df.csv   (per sample)
#   prediction_bubble_across_samples_<mean_type>_avg_rank_table_df.csv
suppressPackageStartupMessages({
    library(dplyr)
    library(ggplot2)
    library(cowplot)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("Usage: Rscript average_prediction_bubble_plot.R <base_dir> <out_dir> [sample_tsv]")
base_dir <- args[1]
out_dir <- args[2]
if (length(args) >= 3 && nzchar(args[3])) {
    samples <- read.delim(args[3], stringsAsFactors = FALSE, check.names = FALSE)
    if (!all(c("folder_name", "sample_name") %in% names(samples))) {
        stop("sample_tsv must have folder_name and sample_name columns")
    }
    samples <- unique(samples[c("folder_name", "sample_name")])
} else {
    samples <- data.frame(
        folder_name = c("HCA", "HCA", "ENCODE", "ENCODE", "10x"),
        sample_name = c("HSB5871", "KTBpool12", "ENCSR056LAM", "ENCSR128ZLB",
                        "10k_PBMC_Multiome_nextgem_Chromium_Controller")
    )
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
r_dir <- if (length(script_arg)) {
    normalizePath(file.path(dirname(sub("^--file=", "", script_arg[1])), ".."))
} else "../One_Shifting/R"
source(file.path(r_dir, "select_best_norm_MLP.R"))
source(file.path(r_dir, "trans_labels.R"))

TRANS_LEVELS <- c("no_trans", "count+1", "sqrt", "sqrt+1", "log2", "log2(count+2)")
MODELS <- c("MLP", "Transformer")
MEAN_TYPES <- c(defined = "undefined correlations excluded",
                undefined_as_zero = "undefined correlations counted as 0")
TASKS <- data.frame(
    task_id = c(0L, 3L, 5L, 1L, 4L, 2L),
    input = c("RNA", "RNA", "RNA", "ATAC", "ATAC", "ATAC"),
    task = c("within_RNA", "cross_RNA_to_ATAC_TF_to_HVG", "cross_RNA_to_ATAC_same_genes",
             "within_ATAC", "cross_ATAC_to_RNA_TF_to_HVG", "cross_ATAC_to_RNA_same_genes"),
    space = c("raw_counts", "original_scale", "original_scale",
              "raw_counts", "original_scale", "original_scale"),
    # x-axis label only (CSV keeps `task`); ATAC = gene-activity matrix, HVG = non-TF HVGs
    label = c("RNA TF \u2192 RNA HVG", "RNA TF \u2192 ATAC HVG", "RNA \u2192 ATAC (same genes)",
              "ATAC TF \u2192 ATAC HVG", "ATAC TF \u2192 RNA HVG", "ATAC \u2192 RNA (same genes)"),
    stringsAsFactors = FALSE
)

task_folder <- function(model, sample, task_id) {
    switch(as.character(task_id),
        "0" = sprintf("%s_within_%s_RNA_raw_target", model, sample),
        "1" = sprintf("%s_within_%s_ATAC_raw_target", model, sample),
        "2" = sprintf("%s_cross_%s_ATAC_to_%s_RNA_same_genes", model, sample, sample),
        "3" = sprintf("%s_cross_%s_RNA_to_%s_ATAC_TF_to_HVG", model, sample, sample),
        "4" = sprintf("%s_cross_%s_ATAC_to_%s_RNA_TF_to_HVG", model, sample, sample),
        "5" = sprintf("%s_cross_%s_RNA_to_%s_ATAC_same_genes", model, sample, sample)
    )
}

# one sample x model x task -> best norm per transformation (6 rows x 2 metrics)
read_one_task <- function(folder, sample, model, k, mean_type) {
    csv <- file.path(base_dir, folder, paste0(sample, "_INPUT_", TASKS$input[k]),
                     task_folder(model, sample, TASKS$task_id[k]), "compare_combinations_trans_norm.csv")
    if (!file.exists(csv)) {
        warning("Missing: ", csv)
        return(NULL)
    }
    best_path <- tempfile(fileext = ".csv")
    on.exit(unlink(best_path))
    invisible(capture.output(select_best_norm_mlp(csv, TASKS$space[k], mean_type, best_path)))
    best <- read.csv(best_path, colClasses = c(REP1_norm = "character", REP1_trans = "character"))
    best <- best[best$REP1_trans %in% TRANS_LEVELS, ]
    if (anyDuplicated(best$REP1_trans)) stop("Duplicated transformation in best norm of ", csv)
    if (!setequal(best$REP1_trans, TRANS_LEVELS)) {
        warning(csv, ": transformation(s) missing: ", paste(setdiff(TRANS_LEVELS, best$REP1_trans), collapse = ", "))
    }
    bind_rows(lapply(c("pearson", "spearman"), function(metric) data.frame(
        sample_name = sample, folder_name = folder, model = model, task_id = TASKS$task_id[k],
        task = TASKS$task[k], space = TASKS$space[k], metric = metric, trans = best$REP1_trans,
        norm = best$REP1_norm, mean_performance = best[[paste0(metric, "_mean")]],
        mean_type = mean_type, source_csv = csv, stringsAsFactors = FALSE)))
}

plot_avg_bubble <- function(avg_df, title_text, out_png) {
    # left bar: average rank over every column (both models, all tasks, both metrics)
    avg_rank_bar <- avg_df %>%
        group_by(trans) %>%
        summarise(avg_rank = mean(avg_rank_perf, na.rm = TRUE), .groups = "drop")
    perf_order <- avg_rank_bar %>% arrange(avg_rank) %>% pull(trans) %>% as.character()
    avg_rank_bar <- avg_rank_bar %>%
        mutate(trans = factor(trans, levels = rev(perf_order)),
               bar_len = max(avg_rank, na.rm = TRUE) - avg_rank + min(avg_rank, na.rm = TRUE),
               section = "Transformation",
               shift_group = if_else(as.character(trans) %in% c("log2(count+2)", "sqrt+1", "count+1"),
                                     "One-shifting", "Original"))

    x_order <- avg_df %>%
        distinct(task_id, task, x_group) %>%
        mutate(task_pos = match(task_id, TASKS$task_id)) %>%
        arrange(task_pos) %>%
        pull(x_group)

    plot_df <- avg_df %>%
        group_by(metric, x_group) %>%
        mutate(bubble_rank = rank(avg_rank_perf, ties.method = "average", na.last = "keep")) %>%
        ungroup() %>%
        mutate(trans = factor(trans, levels = rev(perf_order)),
               x_group = factor(x_group, levels = x_order),
               metric = factor(tools::toTitleCase(metric), levels = c("Pearson", "Spearman")))

    p_main <- ggplot(plot_df, aes(x = x_group, y = trans)) +
        scale_y_discrete(labels = trans_labels) +
        geom_point(aes(size = bubble_rank, fill = avg_mean_performance),
                   shape = 21, color = "transparent", alpha = 0.9) +
        scale_fill_gradient(low = "#FAD7B1", high = "#E76F51",
                            limits = range(plot_df$avg_mean_performance, na.rm = TRUE)) +
        scale_size_continuous(name = "Rank within task", range = c(12, 1.5), limits = c(1, 6),
                              breaks = 1:6, labels = function(x) rep("", length(x))) +
        scale_x_discrete(labels = setNames(TASKS$label, TASKS$task), expand = expansion(add = 0.5)) +
        facet_grid(. ~ metric, scales = "free_x", space = "free_x") +
        guides(fill = guide_colorbar(order = 1, barheight = unit(0.7, "in"),
                                     barwidth = unit(0.18, "in"), title.position = "top"),
               size = guide_legend(order = 2, keyheight = unit(0.18, "in"), keywidth = unit(0.18, "in"),
                                   override.aes = list(size = c(6, 5, 4, 3, 2, 1), fill = "black"))) +
        labs(title = title_text, x = NULL, y = NULL, fill = "Average mean\nr_pred") +
        theme_minimal(base_size = 12) +
        theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
              axis.text.y = element_text(size = 10),
              panel.grid = element_blank(),
              panel.spacing.x = unit(0, "lines"),
              strip.background = element_rect(fill = "grey20", color = "black"),
              strip.text = element_text(color = "white", face = "bold", size = 10),
              legend.position = "right", legend.box = "vertical",
              legend.title = element_text(size = 8), legend.text = element_text(size = 7),
              legend.spacing.y = unit(0.05, "lines"), legend.box.spacing = unit(0.1, "lines"),
              plot.title = element_text(hjust = 0.5, face = "bold", size = 11))

    p_bar <- ggplot(avg_rank_bar, aes(x = bar_len, y = trans, fill = shift_group)) +
        geom_bar(stat = "identity", width = 0.7) +
        scale_fill_manual(values = c("One-shifting" = "#F6B3B3", "Original" = "#A7D7A1"),
                          breaks = c("One-shifting", "Original"), name = NULL,
                          guide = guide_legend(ncol = 1, keywidth = unit(0.18, "in"),
                                               keyheight = unit(0.18, "in"))) +
        scale_x_reverse() +
        facet_grid(. ~ section) +
        theme_minimal() +
        theme(axis.text = element_blank(), axis.title = element_blank(), axis.ticks = element_blank(),
              panel.grid = element_blank(),
              strip.background = element_rect(fill = "grey20", color = "black"),
              strip.text = element_text(color = "white", face = "bold", size = 10),
              legend.position = "bottom", legend.direction = "vertical", legend.justification = "left",
              legend.text = element_text(size = 7), legend.margin = margin(0, 0, 0, 0))

    p <- plot_grid(p_bar, p_main, nrow = 1, rel_widths = c(0.17, 0.83), align = "h", axis = "tb")
    n_x <- n_distinct(plot_df$x_group) * 2
    ggsave(out_png, p, width = max(9, 4 + 0.4 * n_x), height = 5.5, dpi = 300, bg = "white")
}

for (mean_type in names(MEAN_TYPES)) {
    all_df <- bind_rows(lapply(seq_len(nrow(samples)), function(i)
        bind_rows(lapply(MODELS, function(model)
            bind_rows(lapply(seq_len(nrow(TASKS)), function(k)
                read_one_task(samples$folder_name[i], samples$sample_name[i], model, k, mean_type)))))))
    if (nrow(all_df) == 0) stop("No compare CSVs found for ", mean_type)

    # per-sample rank of the 6 transformations within model x task x metric
    all_df <- all_df %>%
        group_by(sample_name, model, task, metric) %>%
        mutate(rank_perf = rank(-mean_performance, ties.method = "average", na.last = "keep")) %>%
        ungroup()

    avg_df <- all_df %>%
        group_by(model, task_id, task, metric, trans) %>%
        summarise(avg_mean_performance = mean(mean_performance, na.rm = TRUE),
                  avg_rank_perf = mean(rank_perf, na.rm = TRUE),
                  sd_rank_perf = sd(rank_perf, na.rm = TRUE),
                  n_sample = n_distinct(sample_name),
                  sample_list = paste(sort(unique(sample_name)), collapse = ";"),
                  norms = paste(norm[order(sample_name)], collapse = ";"),
                  .groups = "drop") %>%
        mutate(x_group = task)

    n_expected <- nrow(samples)
    short <- avg_df %>% filter(n_sample != n_expected)
    if (nrow(short)) warning(mean_type, ": ", nrow(short), " model x task x metric x transformation cell(s) ",
                             "have fewer than ", nrow(samples), " samples (see n_sample column)")

    stem <- file.path(out_dir, paste0("prediction_bubble_across_samples_", mean_type))
    write.csv(all_df, paste0(stem, "_raw_table_df.csv"), row.names = FALSE)
    write.csv(avg_df, paste0(stem, "_avg_rank_table_df.csv"), row.names = FALSE)
    # one figure per model: averaged over the samples only, MLP and Transformer never mixed
    for (model_name in MODELS) {
        model_df <- avg_df %>% filter(model == model_name)
        if (nrow(model_df) == 0) next
        out_png <- file.path(out_dir, paste0("prediction_bubble_across_samples_", model_name, "_", mean_type, ".png"))
        plot_avg_bubble(model_df,
                        sprintf("Average across samples: %s, six prediction tasks\n%s, n = %d",
                                model_name, MEAN_TYPES[[mean_type]], nrow(samples)),
                        out_png)
        cat("[SAVE]", out_png, "\n")
    }
}
