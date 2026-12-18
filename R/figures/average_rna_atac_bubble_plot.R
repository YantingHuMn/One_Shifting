library(dplyr)
library(readr)
library(ggplot2)
source("../One_Shifting/R/trans_labels.R")
library(stringr)
library(cowplot)

args <- commandArgs(trailingOnly = TRUE)

BASE_DIR <- args[1]
TSV_FILES <- str_split(args[2], ",")[[1]]
TSV_FILES <- str_trim(TSV_FILES)
TSV_FILES <- TSV_FILES[TSV_FILES != ""]
sample_index_arg <- args[3]

if (length(args) >= 4 && !is.na(args[4]) && args[4] != "") {
    corr_dirs <- str_split(args[4], ",")[[1]]
    corr_dirs <- str_trim(corr_dirs)
    corr_dirs <- corr_dirs[corr_dirs %in% c("col", "row")]

    if (length(corr_dirs) == 0) {
        stop("args4 must contain 'col', 'row', or 'col,row'.")
    }
} else {
    corr_dirs <- c("col", "row")
}

if (length(args) >= 5 && !is.na(args[5]) && args[5] != "") {
    OUT_DIR <- args[5]
} else {
    stop("args5 must be the output directory.")
}

# args6 (optional): activation sensitivity mode. Not given (or empty) = the original analysis,
# unchanged. "relu" / "gelu" / "leaky_relu" = VAE, DCA_mse and Transformer_denoise at that
# activation, on the samples that have results for every activation (see sensitivity_sources).
sensitivity_mode <- length(args) >= 6 && !is.na(args[6]) && args[6] != ""
if (sensitivity_mode) {
    activation <- args[6]
    if (!activation %in% c("relu", "gelu", "leaky_relu")) {
        stop("args6 must be relu, gelu or leaky_relu, got: ", activation)
    }
} else {
    activation <- "relu"
}
file_prefix <- if (!sensitivity_mode) "" else paste0(activation, "_")

dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

input_types <- c("RNA", "ATAC")

corr_object_map <- c(
    col = "gene",
    row = "cell"
)

data_modes <- c("v1_reverse")

mode_suffix_map <- c(
    v1_reverse = "v1_raw__v2_raw__recon_revtrans_revnorm_no_scVI_mse"
)

# ============================================================
# Get sample names
# ============================================================

# args3: "all", one index list used for every TSV ("1,5"), or one list per TSV in the
# order of args2, separated by ";" ("4,15;1,5;1").
sample_index_list <- str_split(sample_index_arg, ";")[[1]]
if (length(sample_index_list) > 1 && length(sample_index_list) != length(TSV_FILES)) {
    stop("args3 has ", length(sample_index_list), " ';'-separated index lists but args2 has ",
         length(TSV_FILES), " TSV files.")
}

sample_info <- bind_rows(lapply(seq_along(TSV_FILES), function(k) {
    TSV_FILE <- TSV_FILES[k]
    this_index_arg <- str_trim(sample_index_list[min(k, length(sample_index_list))])
    sample_table <- read_tsv(TSV_FILE, show_col_types = FALSE)

    if (tolower(this_index_arg) == "all") {
        sample_indices <- seq_len(nrow(sample_table))
    } else {
        sample_indices <- str_split(this_index_arg, ",")[[1]]
        sample_indices <- as.integer(sample_indices)

        sample_indices <- sample_indices[
            !is.na(sample_indices) &
                sample_indices >= 1 &
                sample_indices <= nrow(sample_table)
        ]
    }

    sample_base_dir <- file.path(
        BASE_DIR,
        str_remove(basename(TSV_FILE), "_input_sample_pairs\\.tsv$")
    )

    tibble(
        sample_name = sample_table[[2]][sample_indices],
        sample_base_dir = sample_base_dir
    )
}))

sample_info <- sample_info %>%
    filter(!is.na(sample_name) & sample_name != "")

sample_names <- sample_info$sample_name

print(sample_names)

# ============================================================
# Activation sensitivity mode only (args6 given)
# ============================================================

# File each method is read from, per activation: "" = the original bubble_plot_summary_* file
# (the method's default activation: relu for VAE / DCA_mse, gelu for Transformer_denoise),
# "<activation>_" = the <activation>_bubble_plot_summary_* file of the extra run.
sensitivity_sources <- list(
    relu       = c(VAE = "",            DCA_mse = "",            Transformer_denoise = "relu_"),
    gelu       = c(VAE = "gelu_",       DCA_mse = "gelu_",       Transformer_denoise = ""),
    leaky_relu = c(VAE = "leaky_relu_", DCA_mse = "leaky_relu_", Transformer_denoise = "leaky_relu_")
)

# per-sample raw summary (all transformations, one best norm each), not the *_table_df.csv
sensitivity_file <- function(sample_name, sample_base_dir, input_type, corr_dir, mode_suffix, prefix) {
    file.path(
        sample_base_dir,
        paste0(sample_name, "_INPUT_", input_type),
        paste0(
            prefix,
            "bubble_plot_summary_",
            corr_dir,
            "_",
            corr_object_map[[corr_dir]],
            "_",
            sub("_no_scVI_mse$", "", mode_suffix),
            ".csv"
        )
    )
}

if (sensitivity_mode) {
    # A sample is kept only if the files of ALL activations exist for both input types and every
    # corr_dir, so relu, gelu and leaky_relu are computed on the same samples. A sample with none
    # of the activation files is left out with a message; one with only some of them stops the run.
    all_prefixes <- unique(unlist(sensitivity_sources))
    keep <- logical(nrow(sample_info))
    for (i in seq_len(nrow(sample_info))) {
        needed <- expand.grid(
            input_type = input_types, corr_dir = corr_dirs, prefix = all_prefixes,
            mode_suffix = unname(mode_suffix_map[data_modes]), stringsAsFactors = FALSE
        )
        needed$path <- vapply(seq_len(nrow(needed)), function(k) sensitivity_file(
            sample_info$sample_name[i], sample_info$sample_base_dir[i], needed$input_type[k],
            needed$corr_dir[k], needed$mode_suffix[k], needed$prefix[k]), character(1))
        found <- file.exists(needed$path)
        if (!any(found[needed$prefix != ""])) {
            message("[Sensitivity] no activation results, sample left out: ", sample_info$sample_name[i])
        } else if (!all(found)) {
            stop("[Sensitivity] ", sample_info$sample_name[i], " has only part of the activation results; missing:\n",
                 paste(needed$path[!found], collapse = "\n"))
        } else {
            keep[i] <- TRUE
        }
    }
    sample_info <- sample_info[keep, ]
    if (nrow(sample_info) == 0) {
        stop("[Sensitivity] no selected sample has results for every activation.")
    }
    sample_names <- sample_info$sample_name
    message("[Sensitivity] activation = ", activation, ", n = ", length(sample_names), " samples: ",
            paste(sample_names, collapse = ", "))
}


# Function: per-sample ranks from a raw bubble summary, the same way
# R/plot_summary_bubble_table.R builds *_table_df.csv (scVI_mse excluded, ranks within
# each method x data_type x metric)
rank_raw_bubble_summary <- function(df) {
    df %>%
        filter(tolower(method) != "scvi_mse") %>%
        group_by(method, data_type, metric) %>%
        mutate(
            rank_perf = rank(-mean_performance, ties.method = "average"),
            rank_residual = rank(mean_residual, ties.method = "average"),
            combined_rank = rank_perf + rank_residual
        ) %>%
        ungroup()
}

# Function: read one table_df file
read_one_bubble_table <- function(sample_name, sample_base_dir, input_type, corr_dir, mode_suffix) {
    corr_object <- corr_object_map[[corr_dir]]

    sample_dir <- file.path(
        sample_base_dir,
        paste0(sample_name, "_INPUT_", input_type)
    )

    if (activation == "relu") {
        file_path <- file.path(
            sample_dir,
            paste0(
                "bubble_plot_summary_",
                corr_dir,
                "_",
                corr_object,
                "_",
                mode_suffix,
                "_table_df.csv"
            )
        )
    } else {
        # no per-sample *_table_df.csv exists for these runs: read the raw summary
        file_path <- file.path(
            sample_dir,
            paste0(
                file_prefix,
                "bubble_plot_summary_",
                corr_dir,
                "_",
                corr_object,
                "_",
                sub("_no_scVI_mse$", "", mode_suffix),
                ".csv"
            )
        )
    }

    if (!file.exists(file_path)) {
        message("[Missing] ", file_path)
        return(NULL)
    }

    df <- read_csv(file_path, show_col_types = FALSE)

    if (activation != "relu") {
        n_dup <- sum(duplicated(df[, c("method", "data_type", "metric", "trans")], fromLast = TRUE))
        if (n_dup > 0) {
            message("[Dedup] ", n_dup, " repeated row(s), keeping the last: ", file_path)
            df <- df[!duplicated(df[, c("method", "data_type", "metric", "trans")], fromLast = TRUE), ]
        }
        df <- rank_raw_bubble_summary(df)
    }

    df <- df %>%
        mutate(
            sample_name = sample_name,
            input_type = input_type,
            corr_dir = corr_dir,
            mode_suffix = mode_suffix,
            source_file = file_path
        )

    return(df)
}

# Function (sensitivity mode only): one sample's VAE, DCA_mse and Transformer_denoise rows at
# `activation`, each method from its own file (sensitivity_sources), ranked within
# method x data_type x metric by rank_raw_bubble_summary. Missing, repeated or mismatched rows stop the run.
read_sensitivity_bubble_table <- function(sample_name, sample_base_dir, input_type, corr_dir, mode_suffix) {
    src <- sensitivity_sources[[activation]]
    expected_data_type <- paste0(sample_name, "_", input_type)

    parts <- lapply(names(src), function(m) {
        file_path <- sensitivity_file(sample_name, sample_base_dir, input_type, corr_dir, mode_suffix, src[[m]])
        if (!file.exists(file_path)) {
            stop("[Missing] ", file_path)
        }
        df <- read_csv(file_path, show_col_types = FALSE) %>%
            filter(method == m) %>%
            mutate(norm = as.character(norm))
        if (nrow(df) == 0) {
            stop("No ", m, " rows in ", file_path)
        }
        if (any(df$data_type != expected_data_type)) {
            stop("data_type other than ", expected_data_type, " in ", file_path)
        }
        if (any(duplicated(df[, c("method", "data_type", "metric", "trans")]))) {
            stop("Repeated ", m, " rows (same metric and trans) in ", file_path)
        }
        if (!setequal(tolower(df$metric), c("pearson", "spearman"))) {
            stop(m, " lacks pearson or spearman rows in ", file_path)
        }
        df %>%
            mutate(
                activation_source = if (src[[m]] == "") "default" else sub("_$", "", src[[m]]),
                source_file = file_path
            )
    })
    df <- bind_rows(parts)

    trans_sets <- df %>%
        group_by(method, metric) %>%
        summarise(trans_set = paste(sort(unique(trans)), collapse = " | "), .groups = "drop")
    if (n_distinct(trans_sets$trans_set) != 1) {
        stop("Methods / metrics cover different transformations for ", expected_data_type, ":\n",
             paste(trans_sets$method, trans_sets$metric, trans_sets$trans_set, collapse = "\n"))
    }

    rank_raw_bubble_summary(df) %>%
        mutate(
            sample_name = sample_name,
            input_type = input_type,
            corr_dir = corr_dir,
            mode_suffix = mode_suffix
        )
}

# Function: aggregate across samples
aggregate_across_samples <- function(all_df) {

    avg_df <- all_df %>%
        group_by(
            input_type,
            corr_dir,
            mode_suffix,
            method,
            metric,
            trans
        ) %>%
        summarise(
            avg_mean_performance = mean(mean_performance, na.rm = TRUE),
            avg_mean_residual = mean(mean_residual, na.rm = TRUE),

            avg_rank_perf = mean(rank_perf, na.rm = TRUE),
            avg_rank_residual = mean(rank_residual, na.rm = TRUE),
            avg_combined_rank = mean(combined_rank, na.rm = TRUE),

            sd_rank_perf = sd(rank_perf, na.rm = TRUE),
            sd_rank_residual = sd(rank_residual, na.rm = TRUE),
            sd_combined_rank = sd(combined_rank, na.rm = TRUE),

            n_sample = n_distinct(sample_name),
            samples = paste(sort(unique(sample_name)), collapse = ";"),
            .groups = "drop"
        ) %>%
        mutate(
            method_combination = paste(method, metric, sep = " | "),

            x_group = paste(
                corr_dir,
                method_combination,
                sep = " | "
            ),

            # keep these columns, although plotting below uses avg_rank directly
            rank_score_perf = max(avg_rank_perf, na.rm = TRUE) + 1 - avg_rank_perf,
            rank_score_residual = max(avg_rank_residual, na.rm = TRUE) + 1 - avg_rank_residual,
            rank_score_combined = max(avg_combined_rank, na.rm = TRUE) + 1 - avg_combined_rank
        )

    return(avg_df)
}

# Function: make x-axis order
make_x_order <- function(avg_df) {

    x_order <- avg_df %>%
        distinct(
            corr_dir,
            method,
            metric,
            method_combination,
            x_group
        ) %>%
        mutate(
            corr_dir = factor(
                corr_dir,
                levels = corr_dirs
            ),
            metric_order = factor(
                tolower(metric),
                levels = c("pearson", "spearman")
            ),
            method_order = factor(
                method,
                levels = c("VAE", "DCA_mse", "scVI_mse", "Transformer_denoise")
            )
        ) %>%
        arrange(
            corr_dir,
            metric_order,
            method_order
        ) %>%
        pull(x_group) %>%
        as.character()

    return(x_order)
}

# Function: plot bubble plot for one correlation metric
# left block: mean r_recon - r_input (bigger = better), right block: mean performance
plot_metric_bubble <- function(avg_df, metric_name, title_text, out_png) {

    # Average rank across all x groups for each transformation
    # smaller avg_rank = better
    avg_rank_perf <- avg_df %>%
        group_by(trans) %>%
        summarise(
            avg_rank = mean(avg_combined_rank, na.rm = TRUE),
            .groups = "drop"
        )

    # Transformation order: best average rank first
    perf_order <- avg_rank_perf %>%
        arrange(avg_rank) %>%
        pull(trans) %>%
        as.character()

    # Put best transformation on top of y-axis
    avg_rank_perf <- avg_rank_perf %>%
        mutate(
            trans = factor(trans, levels = rev(perf_order)),
            bar_len = max(avg_rank, na.rm = TRUE) - avg_rank + min(avg_rank, na.rm = TRUE)
        )

    # shared color-bar limits: Pearson and Spearman together, so both figures use one scale
    diff_limits <- range(-avg_df$avg_mean_residual, na.rm = TRUE)
    perf_limits <- range(avg_df$avg_mean_performance, na.rm = TRUE)

    avg_df <- avg_df %>%
        filter(tolower(metric) == metric_name)

    x_order <- make_x_order(avg_df)

    x_labels <- avg_df %>%
        distinct(x_group, method) %>%
        { setNames(recode(.$method, VAE = "VAE_mse", Transformer_denoise = "Transformer_mse"), .$x_group) }

    block_levels <- c("Mean r_recon - r_input", "Mean performance")

    plot_df <- avg_df %>%
        group_by(x_group) %>%
        mutate(
            bubble_rank_residual = rank(avg_rank_residual, ties.method = "average", na.last = "keep"),
            bubble_rank_perf = rank(avg_rank_perf, ties.method = "average", na.last = "keep")
        ) %>%
        ungroup() %>%
        mutate(
            trans = factor(trans, levels = rev(perf_order)),
            x_group = factor(x_group, levels = x_order),
            avg_mean_r_diff = -avg_mean_residual
        )

    plot_df_diff <- plot_df %>%
        mutate(block = factor(block_levels[1], levels = block_levels))

    plot_df_perf <- plot_df %>%
        mutate(block = factor(block_levels[2], levels = block_levels))

    p_main <- ggplot(
        NULL,
        aes(
            x = x_group,
            y = trans
        )
    ) + scale_y_discrete(labels = trans_labels) + geom_point(
            data = plot_df_diff,
            aes(
                size = bubble_rank_residual,
                color = avg_mean_r_diff
            ),
            alpha = 0.9
        ) + geom_point(
            data = plot_df_perf,
            aes(
                size = bubble_rank_perf,
                fill = avg_mean_performance
            ),
            shape = 21,
            color = "transparent",
            alpha = 0.9
        ) + scale_color_gradient(
                low = "#E6F0FF",
                high = "#4E79B7",
                limits = diff_limits
            ) + scale_fill_gradient(
                low = "#FAD7B1",
                high = "#E76F51",
                limits = perf_limits
            ) + scale_size_continuous(
                name = "Rank within method",
                range = c(12, 1.5),
                limits = c(1, 6),
                breaks = 1:6,
                labels = function(x) rep("", length(x))
            ) + scale_x_discrete(
                labels = x_labels,
                expand = expansion(add = 0.5)
            ) + facet_grid(
                . ~ block,
                scales = "free_x",
                space = "free_x"
            ) + guides(
                color = guide_colorbar(
                    order = 1,
                    barheight = unit(0.7, "in"),
                    barwidth = unit(0.18, "in"),
                    title.position = "top"
                ),
                fill = guide_colorbar(
                    order = 2,
                    barheight = unit(0.7, "in"),
                    barwidth = unit(0.18, "in"),
                    title.position = "top"
                ),
                size = guide_legend(
                    order = 3,
                    keyheight = unit(0.18, "in"),
                    keywidth = unit(0.18, "in"),
                    override.aes = list(size = c(6, 5, 4, 3, 2, 1))
                )
            ) + labs(
                title = title_text,
                x = NULL,
                y = NULL,
                color = "Average mean\n(r_recon - r_input)",
                fill = "Average mean\nr_recon"
            ) + theme_minimal(base_size = 12) +
                theme(
                    axis.text.x = element_text(angle = 45, hjust = 1, size = 8),
                    axis.text.y = element_text(size = 10),
                    panel.grid = element_blank(),
                    panel.spacing.x = unit(0, "lines"),
                    strip.background = element_rect(fill = "grey20", color = "black"),
                    strip.text = element_text(color = "white", face = "bold", size = 10),
                    legend.position = "right",
                    legend.box = "vertical",
                    legend.title = element_text(size = 8),
                    legend.text = element_text(size = 7),
                    legend.spacing.y = unit(0.05, "lines"),
                    legend.box.spacing = unit(0.1, "lines"),
                    plot.title = element_text(hjust = 0.5, face = "bold")
                )

    p_bar <- ggplot(
        avg_rank_perf %>% mutate(
            section = "Transformation",
            shift_group = if_else(
                as.character(trans) %in% c("log2(count+2)", "sqrt+1", "count+1"),
                "One-shifting",
                "Original"
            )
        ),
        aes(x = bar_len, y = trans, fill = shift_group)
    ) +
        geom_bar(stat = "identity", width = 0.7) +
        scale_fill_manual(
            values = c("One-shifting" = "#F6B3B3", "Original" = "#A7D7A1"),
            breaks = c("One-shifting", "Original"),
            labels = c("One-shifting", "Original"),
            name = NULL,
            guide = guide_legend(
                ncol = 1,
                keywidth = unit(0.18, "in"),
                keyheight = unit(0.18, "in")
            )
        ) +
        scale_x_reverse() +
        facet_grid(. ~ section) +
        theme_minimal() +
        theme(
            axis.text.y = element_blank(),
            axis.title.y = element_blank(),
            axis.ticks.y = element_blank(),
            axis.text.x = element_blank(),
            axis.title.x = element_blank(),
            axis.ticks.x = element_blank(),
            panel.grid = element_blank(),
            strip.background = element_rect(fill = "grey20", color = "black"),
            strip.text = element_text(color = "white", face = "bold", size = 10),
            legend.position = "bottom",
            legend.direction = "vertical",
            legend.justification = "left",
            legend.text = element_text(size = 7),
            legend.margin = margin(0, 0, 0, 0)
        )

    p <- plot_grid(
        p_bar,
        p_main,
        nrow = 1,
        rel_widths = c(0.15, 0.85),
        align = "h",
        axis = "tb"
    )

    # wider plot because x-axis can have 24 columns
    n_x_group <- n_distinct(plot_df$x_group)
    plot_width <- max(10, 4 + 0.5 * n_x_group)

    n_x_group <- n_distinct(plot_df$x_group)
    plot_width <- max(8, 3 + 0.4 * n_x_group)

    ggsave(out_png, p, width = plot_width, height = 4, dpi = 300)
}


# Main
all_aggregated <- list()
title_tag <- if (!sensitivity_mode) "" else paste0("\n", activation, ", n = ", nrow(sample_info))

for (input_type in input_types) {
    for (data_mode in data_modes) {

        mode_suffix <- mode_suffix_map[[data_mode]]

        message("========================================")
        message("Processing combined plot: ", input_type, " | ", mode_suffix, " | ", activation)
        message("corr_dir groups: ", paste(corr_dirs, collapse = ", "))
        message("========================================")

        df_list_all <- list()

        for (corr_dir in corr_dirs) {

            df_list <- lapply(seq_len(nrow(sample_info)), function(i) {
                if (sensitivity_mode) {
                    return(read_sensitivity_bubble_table(
                        sample_name = sample_info$sample_name[i],
                        sample_base_dir = sample_info$sample_base_dir[i],
                        input_type = input_type,
                        corr_dir = corr_dir,
                        mode_suffix = mode_suffix
                    ))
                }
                read_one_bubble_table(
                    sample_name = sample_info$sample_name[i],
                    sample_base_dir = sample_info$sample_base_dir[i],
                    input_type = input_type,
                    corr_dir = corr_dir,
                    mode_suffix = mode_suffix
                )
            })

            df_list_all <- c(df_list_all, df_list)
        }

        all_df <- bind_rows(df_list_all)

        if (nrow(all_df) == 0) {
            message("[Skip] No files found for: ", input_type, " | ", mode_suffix)
            next
        }

        avg_df <- aggregate_across_samples(all_df)

        if (sensitivity_mode) {
            short <- avg_df %>% filter(n_sample != nrow(sample_info))
            if (nrow(short) > 0 || !setequal(unique(avg_df$method), names(sensitivity_sources[[activation]]))) {
                stop("[Sensitivity] ", input_type, ": not every method / metric / transformation has all ",
                     nrow(sample_info), " samples, or a method is missing.")
            }
        }

        raw_out_csv <- file.path(
            OUT_DIR,
            paste0(
                file_prefix, "bubble_plot_summary_", input_type, "_col_row_",
                mode_suffix,
                "_across_samples_raw_table_df.csv"
            )
        )

        avg_out_csv <- file.path(
            OUT_DIR,
            paste0(
                file_prefix, "bubble_plot_summary_", input_type, "_col_row_",
                mode_suffix,
                "_across_samples_avg_rank_table_df.csv"
            )
        )

        pearson_out_png <- file.path(
            OUT_DIR,
            paste0(
                file_prefix, "bubble_plot_summary_", input_type, "_col_row_",
                mode_suffix,
                "_across_samples_avg_rank_pearson.png"
            )
        )

        spearman_out_png <- file.path(
            OUT_DIR,
            paste0(
                file_prefix, "bubble_plot_summary_", input_type, "_col_row_",
                mode_suffix,
                "_across_samples_avg_rank_spearman.png"
            )
        )

        write_csv(all_df, raw_out_csv)
        write_csv(avg_df, avg_out_csv)

        plot_metric_bubble(
            avg_df,
            metric_name = "pearson",
            title_text = paste0(
                "Average Pearson across Samples: ", input_type, title_tag
            ),
            out_png = pearson_out_png
        )

        plot_metric_bubble(
            avg_df,
            metric_name = "spearman",
            title_text = paste0(
                "Average Spearman across Samples: ", input_type, title_tag
            ),
            out_png = spearman_out_png
        )

        all_aggregated[[paste(input_type, mode_suffix, sep = "__")]] <- avg_df

        message("[Saved] ", raw_out_csv)
        message("[Saved] ", avg_out_csv)
        message("[Saved] ", pearson_out_png)
        message("[Saved] ", spearman_out_png)
    }
}


# Save one combined summary table for all input types and modes
combined_avg_df <- bind_rows(all_aggregated)

combined_out_csv <- file.path(
    OUT_DIR,
    paste0(file_prefix, "bubble_plot_summary_all_input_types_v1_reverse_v2_no_trans_across_samples_avg_rank_table_df.csv")
)

write_csv(combined_avg_df, combined_out_csv)

message("Done.")
message("Combined summary saved to: ", combined_out_csv)