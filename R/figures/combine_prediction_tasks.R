# Combine existing raw-target prediction figures and draw a six-task bubble plot; no training.
# Usage: Rscript combine_prediction_tasks.R <base_dir> <out_dir> [sample_tsv]
#
# Two ways to average the gene-wise correlations (both already computed upstream by
# mlp_common.summarize into compare_combinations_trans_norm.csv; nothing is recomputed here):
#   defined           : genes with an undefined correlation (constant prediction or truth)
#                       are EXCLUDED  -> mean_pearson_defined / mean_spearman_defined
#   undefined_as_zero : undefined correlations are counted as 0, denominator = all target genes
#                       -> mean_pearson_all_undefined_as_zero / mean_spearman_all_undefined_as_zero
# Outputs per sample x model x mean_type (PNG only):
#   <sample>_<model>_six_tasks_raw_target[_undefined_as_zero].png
#       six existing pearson_vs_spearman panels (figures/ or figures_undefined_as_zero/)
#   <sample>_<model>_six_tasks_bubble_<mean_type>_performance.png  (+ .csv, _table_df.csv,
#   _avg_rank_perf.csv)
#       bubble plot of the same six tasks, best norm per transformation chosen with
#       select_best_norm_MLP.R and drawn with plot_summary_bubble_table_MLP.R (same rule and
#       style as inst/scripts/run_MLP_bubble_plot.sh)
suppressPackageStartupMessages({
    library(grid)
    library(png)
})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("Usage: Rscript combine_prediction_tasks.R <base_dir> <out_dir> [sample_tsv]")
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
manifest <- list()

# shared best-norm rule and bubble style (One_Shifting/R), located from this script's path
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
r_dir <- if (length(script_arg)) {
    normalizePath(file.path(dirname(sub("^--file=", "", script_arg[1])), ".."))
} else "../One_Shifting/R"
source(file.path(r_dir, "select_best_norm_MLP.R"))
source(file.path(r_dir, "plot_summary_bubble_table_MLP.R"))
source(file.path(r_dir, "trans_labels.R"))

TRANS_LEVELS <- c("no_trans", "count+1", "sqrt", "sqrt+1", "log2", "log2(count+2)")
MEAN_TYPES <- list(
    defined = list(fig_subdir = "figures", png_pattern = "pearson_vs_spearman\\.png$",
                   stem_suffix = "", text = "undefined correlations excluded"),
    undefined_as_zero = list(fig_subdir = "figures_undefined_as_zero",
                             png_pattern = "pearson_vs_spearman_undefined_as_zero\\.png$",
                             stem_suffix = "_undefined_as_zero", text = "undefined correlations counted as 0")
)

# Top row: RNA input (0, 3, 5). Bottom row: ATAC input (1, 4, 2).
task_ids <- c(0L, 3L, 5L, 1L, 4L, 2L)
task_modalities <- c("RNA", "RNA", "RNA", "ATAC", "ATAC", "ATAC")

task_folder <- function(model, sample, task) {
    switch(as.character(task),
        "0" = sprintf("%s_within_%s_RNA_raw_target", model, sample),
        "1" = sprintf("%s_within_%s_ATAC_raw_target", model, sample),
        "2" = sprintf("%s_cross_%s_ATAC_to_%s_RNA_same_genes", model, sample, sample),
        "3" = sprintf("%s_cross_%s_RNA_to_%s_ATAC_TF_to_HVG", model, sample, sample),
        "4" = sprintf("%s_cross_%s_ATAC_to_%s_RNA_TF_to_HVG", model, sample, sample),
        "5" = sprintf("%s_cross_%s_RNA_to_%s_ATAC_same_genes", model, sample, sample)
    )
}
# bubble column label (same data_type names as run_MLP_bubble_plot.sh)
task_label <- function(task) {
    switch(as.character(task),
        "0" = "within_raw_RNA", "1" = "within_raw_ATAC",
        "2" = "cross_ATAC_to_RNA_same_genes", "3" = "cross_RNA_to_ATAC_TF_to_HVG",
        "4" = "cross_ATAC_to_RNA_TF_to_HVG", "5" = "cross_RNA_to_ATAC_same_genes")
}

for (i in seq_len(nrow(samples))) {
    sample <- samples$sample_name[i]
    folder <- samples$folder_name[i]
    for (model in c("MLP", "Transformer")) {
    for (mean_type in names(MEAN_TYPES)) {
        mt <- MEAN_TYPES[[mean_type]]
        panels <- vector("list", 6)
        bubble_rows <- list()
        for (j in seq_along(task_ids)) {
            task <- task_ids[j]
            experiment <- task_folder(model, sample, task)
            exp_dir <- file.path(base_dir, folder, paste0(sample, "_INPUT_", task_modalities[j]), experiment)
            fig_dir <- file.path(exp_dir, mt$fig_subdir)
            candidates <- list.files(fig_dir, pattern = mt$png_pattern, full.names = TRUE)
            # Restrict cross tasks to original scale and within tasks to raw counts.
            scale_tag <- if (task %in% c(0L, 1L)) "raw_counts" else "original_scale"
            candidates <- candidates[grepl(scale_tag, basename(candidates), fixed = TRUE)]
            path <- if (length(candidates) == 1) candidates[1] else NA_character_
            status <- if (length(candidates) == 0) "missing" else if (length(candidates) > 1) "ambiguous" else "ok"
            raster <- NULL
            if (status == "ok") {
                raster <- tryCatch(readPNG(path), error = function(e) {
                    warning(sprintf("Could not read %s: %s", path, conditionMessage(e)))
                    NULL
                })
                if (is.null(raster)) status <- "unreadable"
            }
            label <- if (status == "ok") basename(path) else paste0(experiment, " [", status, "]")
            panels[[j]] <- list(raster = raster, label = label, status = status, task = task)
            if (status != "ok") warning(sprintf("%s / %s / %s / task %s: %s (%s)",
                                                sample, model, mean_type, task, status, fig_dir))

            # bubble rows: best norm per transformation from the task's compare CSV
            compare_csv <- file.path(exp_dir, "compare_combinations_trans_norm.csv")
            bubble_status <- "missing"
            if (file.exists(compare_csv)) {
                best_path <- tempfile(fileext = ".csv")
                best <- tryCatch({
                    invisible(capture.output(select_best_norm_mlp(compare_csv, scale_tag, mean_type, best_path)))
                    read.csv(best_path, colClasses = c(REP1_norm = "character", REP1_trans = "character"))
                }, error = function(e) {
                    warning(sprintf("%s: %s", compare_csv, conditionMessage(e))); NULL
                })
                unlink(best_path)
                if (!is.null(best)) {
                    missing_trans <- setdiff(TRANS_LEVELS, best$REP1_trans)
                    bubble_status <- if (length(missing_trans)) paste0("ok_missing_trans:", paste(missing_trans, collapse = ";")) else "ok"
                    for (trans_val in intersect(TRANS_LEVELS, best$REP1_trans)) {
                        row <- best[best$REP1_trans == trans_val, ][1, ]
                        for (metric in c("pearson", "spearman")) {
                            bubble_rows[[length(bubble_rows) + 1]] <- data.frame(
                                method = model, data_type = task_label(task), metric = metric,
                                trans = trans_val, norm = as.character(row$REP1_norm),
                                mean_performance = round(row[[paste0(metric, "_mean")]], 6),
                                mean_type = mean_type, stringsAsFactors = FALSE)
                        }
                    }
                } else bubble_status <- "error"
            }
            if (bubble_status != "ok") warning(sprintf("%s / %s / %s / task %s bubble: %s (%s)",
                                                       sample, model, mean_type, task, bubble_status, compare_csv))
            manifest[[length(manifest) + 1]] <- data.frame(
                folder_name = folder, sample_name = sample, model = model, mean_type = mean_type,
                task_id = task, figure_directory = fig_dir, source_png = path, status = status,
                compare_csv = compare_csv, bubble_status = bubble_status,
                stringsAsFactors = FALSE)
        }

        draw_figure <- function() {
            grid.newpage()
            grid.text(paste(sample, model, mt$text, sep = " | "), x = .5, y = .98,
                      gp = gpar(fontsize = 16, fontface = "bold"))
            pushViewport(viewport(x = .5, y = .47, width = .98, height = .91,
                                  layout = grid.layout(2, 3)))
            for (j in seq_along(panels)) {
                panel <- panels[[j]]
                pushViewport(viewport(layout.pos.row = ceiling(j / 3), layout.pos.col = (j - 1) %% 3 + 1))
                starts <- seq.int(1L, nchar(panel$label), by = 64L)
                label <- paste(substring(panel$label, starts, pmin(starts + 63L, nchar(panel$label))), collapse = "\n")
                grid.text(paste0("Task ", panel$task, "\n", label), x = .5, y = .99,
                          just = "top", gp = gpar(fontsize = 8, lineheight = 1.05))
                pushViewport(viewport(x = .5, y = .43, width = .97, height = .80))
                if (!is.null(panel$raster)) {
                    dims <- dim(panel$raster)
                    # Fit without stretching; each cell has physical width 18*.98/3*.97
                    # and height 12*.91/2*.80 inches.
                    box_ratio <- (18 * .98 / 3 * .97) / (12 * .91 / 2 * .80)
                    ratio <- dims[2] / dims[1]
                    w <- if (ratio >= box_ratio) 1 else ratio / box_ratio
                    h <- if (ratio >= box_ratio) box_ratio / ratio else 1
                    grid.raster(panel$raster, width = unit(w, "npc"), height = unit(h, "npc"), interpolate = TRUE)
                } else {
                    grid.rect(gp = gpar(fill = "grey97", col = "grey80"))
                    grid.text(toupper(panel$status), gp = gpar(col = "grey40", fontsize = 13))
                }
                popViewport(2)
            }
            popViewport()
        }
        stem <- file.path(out_dir, paste0(sample, "_", model, "_six_tasks_raw_target", mt$stem_suffix))
        grDevices::png(paste0(stem, ".png"), width = 18, height = 12, units = "in", res = 250, bg = "white")
        tryCatch(draw_figure(), finally = grDevices::dev.off())
        cat("[SAVE]", paste0(stem, ".png"), "\n")

        # six-task bubble plot (PNG only; plot_summary_bubble_table_mlp writes _performance.png)
        bubble_csv <- file.path(out_dir, paste0(sample, "_", model, "_six_tasks_bubble_", mean_type, ".csv"))
        if (length(bubble_rows)) {
            write.csv(do.call(rbind, bubble_rows), bubble_csv, row.names = FALSE, quote = FALSE)
            plot_summary_bubble_table_mlp(bubble_csv, sprintf(
                "%s %s: six prediction tasks, mean gene-wise correlation, %s", sample, model, mt$text))
            cat("[SAVE]", sub("\\.csv$", "_performance.png", bubble_csv), "\n")
        } else {
            warning(sprintf("%s / %s / %s: no bubble rows, bubble plot skipped", sample, model, mean_type))
        }
    }
    }
}
write.csv(do.call(rbind, manifest), file.path(out_dir, "prediction_six_tasks_manifest.csv"), row.names = FALSE)
